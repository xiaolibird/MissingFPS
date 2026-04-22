"""GraphSGAN training orchestrator with WGAN-GP support.

Modernized from P1-scripts/GraphSGAN.py and GraphSGAN (1).py:
- Removed all Variable() wrapping
- torch.no_grad() replaces volatile=True
- torch.utils.tensorboard replaces tensorboardX
- state_dict() for model saving
- Rebuilt WGAN-GP training method
"""

import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.nn.parameter import Parameter

from .functional import log_sum_exp, pull_away_term
from .metrics_logger import MetricsLogger


class GraphSGAN:
    def __init__(self, G, D, dataset, config, class_weight=None):
        """Initialize GraphSGAN.

        Args:
            G: Generator network
            D: Discriminator network
            dataset: FeatureGraphDataset instance
            config: Config dataclass
            class_weight: Optional Tensor of shape (m,) for weighting supervised loss
                         per class. None means uniform weighting.
        """
        self.G = G
        self.D = D
        self.dataset = dataset
        self.config = config
        self.class_weight = class_weight

        # Build embedding layer from pre-computed embeddings
        self.embedding_layer = nn.Embedding(dataset.n, dataset.d)
        self.embedding_layer.weight = Parameter(
            torch.tensor(dataset.embeddings, dtype=torch.float32)
        )
        self.embedding_layer.weight.requires_grad = False  # Freeze embeddings

        # Device
        self.device = torch.device("cuda" if config.cuda and torch.cuda.is_available() else "cpu")
        self.G.to(self.device)
        self.D.to(self.device)
        # embedding_layer stays on CPU (embeddings are large)

        # Optimizers
        self.Doptim = optim.Adam(self.D.parameters(), lr=config.lr, betas=(config.momentum, 0.999))
        self.Goptim = optim.Adam(self.G.parameters(), lr=config.lr, betas=(config.momentum, 0.999))

        # Metrics logger (always active)
        self.logger = MetricsLogger(log_dir=config.results_dir)

        # Optional TensorBoard
        self.tb_writer = None
        if config.use_tensorboard:
            from torch.utils.tensorboard import SummaryWriter

            self.tb_writer = SummaryWriter(log_dir=config.logdir)

    def make_input(self, ids, feature):
        """Concatenate raw features with frozen embeddings.

        Args:
            ids: LongTensor of node IDs
            feature: FloatTensor of node features

        Returns:
            Concatenated tensor on self.device
        """
        with torch.no_grad():
            embedding = self.embedding_layer(ids).detach()
        x = torch.cat((feature, embedding), dim=1)
        return x.to(self.device)

    def trainD(self, idf_label, y, idf_unlabel):
        """Discriminator training step.

        Loss = supervised_CE + unlabel_weight * unsupervised + entropy + pull_away

        Returns:
            (loss_supervised, loss_unsupervised, accuracy)
        """
        x_label = self.make_input(*idf_label)
        x_unlabel = self.make_input(*idf_unlabel)
        y = y.to(self.device)

        # Forward passes
        output_label = self.D(x_label, cuda=self.config.cuda)
        mom_un, output_unlabel = self.D(x_unlabel, cuda=self.config.cuda, feature=True)

        # Generator produces fakes
        fake = self.G(x_unlabel.size(0), cuda=self.config.cuda)
        fake = fake.view(x_unlabel.size()).detach()
        output_fake = self.D(fake, cuda=self.config.cuda)

        # Losses
        logz_label = log_sum_exp(output_label)
        logz_unlabel = log_sum_exp(output_unlabel)
        logz_fake = log_sum_exp(output_fake)

        prob_label = torch.gather(output_label, 1, y.unsqueeze(1))
        if self.class_weight is not None:
            sample_weights = self.class_weight.to(self.device)[y]
            loss_supervised = -torch.mean(sample_weights * prob_label.squeeze()) + torch.mean(
                logz_label
            )
        else:
            loss_supervised = -torch.mean(prob_label) + torch.mean(logz_label)

        loss_unsupervised = 0.5 * (
            -torch.mean(logz_unlabel)
            + torch.mean(F.softplus(logz_unlabel))
            + torch.mean(F.softplus(logz_fake))
        )

        entropy = -torch.mean(
            F.softmax(output_unlabel, dim=1) * F.log_softmax(output_unlabel, dim=1)
        )
        pt = pull_away_term(mom_un)

        loss = loss_supervised
        if not self.config.disable_unsupervised:
            loss = loss + self.config.unlabel_weight * loss_unsupervised
        if not self.config.disable_entropy:
            loss = loss + entropy
        if not self.config.disable_pull_away:
            loss = loss + pt

        acc = torch.mean((output_label.max(1)[1] == y).float())

        self.Doptim.zero_grad()
        loss.backward()
        self.Doptim.step()

        return (loss_supervised.item(), loss_unsupervised.item(), acc.item())

    def trainG(self, idf_unlabel):
        """Generator training step.

        Loss = feature_matching + pull_away

        Returns:
            loss value
        """
        x_unlabel = self.make_input(*idf_unlabel)

        fake = self.G(x_unlabel.size(0), cuda=self.config.cuda)
        fake = fake.view(x_unlabel.size())

        mom_gen, output_fake = self.D(fake, feature=True, cuda=self.config.cuda)
        mom_unlabel, output_unlabel = self.D(x_unlabel, feature=True, cuda=self.config.cuda)

        loss_pt = (
            pull_away_term(mom_gen) if not self.config.disable_pull_away else torch.tensor(0.0)
        )
        loss_fm = torch.mean(torch.abs(torch.mean(mom_gen, dim=0) - torch.mean(mom_unlabel, dim=0)))

        loss = loss_fm + loss_pt

        self.Goptim.zero_grad()
        self.Doptim.zero_grad()
        loss.backward()
        self.Goptim.step()

        return loss.item()

    def calc_gradient_penalty(self, real_data, fake_data):
        """Gradient penalty for WGAN-GP.

        Interpolates between real and fake, computes D output, then
        penalizes (||grad_D|| - 1)^2.
        """
        batch_size = real_data.size(0)
        alpha = torch.rand(batch_size, 1, device=self.device)
        alpha = alpha.expand_as(real_data)

        interpolated = alpha * real_data + (1 - alpha) * fake_data
        interpolated.requires_grad_(True)

        d_interpolated = self.D(interpolated, cuda=self.config.cuda)
        logz = log_sum_exp(d_interpolated)

        gradients = torch.autograd.grad(
            outputs=logz,
            inputs=interpolated,
            grad_outputs=torch.ones_like(logz),
            create_graph=True,
            retain_graph=True,
        )[0]

        gradients = gradients.view(batch_size, -1)
        gradient_penalty = ((gradients.norm(2, dim=1) - 1) ** 2).mean()
        return gradient_penalty

    def train_with_wgan_gp(self, print_every=1):
        """Training loop with WGAN-GP.

        Discriminator: supervised + unsupervised + entropy + pull_away + λ*GP
        Generator: feature_matching + pull_away (trained less frequently)

        Args:
            print_every: Print training stats every N epochs. 0 to suppress all output.

        Returns:
            dict of final metrics
        """
        NUM_BATCH = self.config.num_batches_per_epoch

        for epoch in range(self.config.epochs):
            self.G.train()
            self.D.train()

            loss_sup_total = 0.0
            loss_unsup_total = 0.0
            loss_gen_total = 0.0
            acc_total = 0.0
            gp_total = 0.0
            gen_steps = 0

            for batch_num in range(NUM_BATCH):
                idf_unlabel1 = self.dataset.unlabel_batch(self.config.batch_size)
                idf_unlabel2 = self.dataset.unlabel_batch(self.config.batch_size)
                id0, xf, y = self.dataset.label_batch(self.config.batch_size)

                # --- Train D ---
                x_label = self.make_input(id0, xf)
                x_unlabel = self.make_input(*idf_unlabel1)
                y_dev = y.to(self.device)

                output_label = self.D(x_label, cuda=self.config.cuda)
                mom_un, output_unlabel = self.D(x_unlabel, cuda=self.config.cuda, feature=True)

                fake = self.G(x_unlabel.size(0), cuda=self.config.cuda)
                fake = fake.view(x_unlabel.size()).detach()
                output_fake = self.D(fake, cuda=self.config.cuda)

                logz_label = log_sum_exp(output_label)
                logz_unlabel = log_sum_exp(output_unlabel)
                logz_fake = log_sum_exp(output_fake)

                prob_label = torch.gather(output_label, 1, y_dev.unsqueeze(1))
                if self.class_weight is not None:
                    sample_weights = self.class_weight.to(self.device)[y_dev]
                    loss_supervised = -torch.mean(
                        sample_weights * prob_label.squeeze()
                    ) + torch.mean(logz_label)
                else:
                    loss_supervised = -torch.mean(prob_label) + torch.mean(logz_label)
                loss_unsupervised = 0.5 * (
                    -torch.mean(logz_unlabel)
                    + torch.mean(F.softplus(logz_unlabel))
                    + torch.mean(F.softplus(logz_fake))
                )
                entropy = -torch.mean(
                    F.softmax(output_unlabel, dim=1) * F.log_softmax(output_unlabel, dim=1)
                )
                pt = pull_away_term(mom_un)

                # Gradient penalty
                if not self.config.disable_gradient_penalty:
                    gp = self.calc_gradient_penalty(x_unlabel, fake)
                else:
                    gp = torch.tensor(0.0)

                loss_d = loss_supervised
                if not self.config.disable_unsupervised:
                    loss_d = loss_d + self.config.unlabel_weight * loss_unsupervised
                if not self.config.disable_entropy:
                    loss_d = loss_d + entropy
                if not self.config.disable_pull_away:
                    loss_d = loss_d + pt
                if not self.config.disable_gradient_penalty:
                    loss_d = loss_d + self.config.lambda_gp * gp

                acc = torch.mean((output_label.max(1)[1] == y_dev).float())

                self.Doptim.zero_grad()
                loss_d.backward()
                self.Doptim.step()

                loss_sup_total += loss_supervised.item()
                loss_unsup_total += loss_unsupervised.item()
                acc_total += acc.item()
                gp_total += gp.item()

                # --- Train G (less frequently, per GraphSGAN(1).py pattern) ---
                if (batch_num + 1) % self.config.log_interval == 0:
                    x_unlabel2 = self.make_input(*idf_unlabel2)
                    fake2 = self.G(x_unlabel2.size(0), cuda=self.config.cuda)
                    fake2 = fake2.view(x_unlabel2.size())

                    mom_gen, _ = self.D(fake2, feature=True, cuda=self.config.cuda)
                    mom_unlabel, _ = self.D(x_unlabel2, feature=True, cuda=self.config.cuda)

                    loss_pt = (
                        pull_away_term(mom_gen)
                        if not self.config.disable_pull_away
                        else torch.tensor(0.0)
                    )
                    loss_fm = torch.mean(
                        torch.abs(torch.mean(mom_gen, dim=0) - torch.mean(mom_unlabel, dim=0))
                    )
                    loss_g = loss_fm + loss_pt

                    self.Goptim.zero_grad()
                    self.Doptim.zero_grad()
                    loss_g.backward()
                    self.Goptim.step()

                    loss_gen_total += loss_g.item()
                    gen_steps += 1

            # Epoch averages
            loss_sup_avg = loss_sup_total / NUM_BATCH
            loss_unsup_avg = loss_unsup_total / NUM_BATCH
            loss_gen_avg = loss_gen_total / max(gen_steps, 1)
            acc_avg = acc_total / NUM_BATCH
            gp_avg = gp_total / NUM_BATCH

            # Evaluate
            metrics = self.eval_metrics()

            if print_every > 0 and (epoch % print_every == 0 or epoch == self.config.epochs - 1):
                print(
                    f"Epoch {epoch}: loss_sup={loss_sup_avg:.4f} "
                    f"loss_unsup={loss_unsup_avg:.4f} loss_gen={loss_gen_avg:.4f} "
                    f"train_acc={acc_avg:.4f} gp={gp_avg:.4f} | "
                    f"test_acc={metrics['accuracy']:.4f} auc={metrics['auc']:.4f} "
                    f"f1={metrics['f1']:.4f}"
                )
                sys.stdout.flush()

            # Log metrics
            self.logger.log_epoch(
                epoch,
                loss_sup=loss_sup_avg,
                loss_unsup=loss_unsup_avg,
                loss_gen=loss_gen_avg,
                train_acc=acc_avg,
                gradient_penalty=gp_avg,
                **metrics,
            )

            if self.tb_writer:
                self.tb_writer.add_scalars(
                    "loss",
                    {
                        "supervised": loss_sup_avg,
                        "unsupervised": loss_unsup_avg,
                        "generator": loss_gen_avg,
                    },
                    epoch,
                )
                self.tb_writer.add_scalar("gp", gp_avg, epoch)
                for k, v in metrics.items():
                    self.tb_writer.add_scalar(f"eval/{k}", v, epoch)

        # Final evaluation + save
        final_metrics = self.eval_metrics(save_predictions=True)
        self.save_model()
        self.logger.save_all()

        return final_metrics

    def train(self, print_every=1):
        """Standard training loop (without WGAN-GP)."""
        NUM_BATCH = self.config.num_batches_per_epoch

        for epoch in range(self.config.epochs):
            self.G.train()
            self.D.train()

            loss_sup_total = loss_unsup_total = loss_gen_total = acc_total = 0.0

            for batch_num in range(NUM_BATCH):
                idf_unlabel1 = self.dataset.unlabel_batch(self.config.batch_size)
                idf_unlabel2 = self.dataset.unlabel_batch(self.config.batch_size)
                id0, xf, y = self.dataset.label_batch(self.config.batch_size)

                ll, lu, acc = self.trainD((id0, xf), y, idf_unlabel1)
                loss_sup_total += ll
                loss_unsup_total += lu
                acc_total += acc

                lg = self.trainG(idf_unlabel2)
                loss_gen_total += lg

            loss_sup_avg = loss_sup_total / NUM_BATCH
            loss_unsup_avg = loss_unsup_total / NUM_BATCH
            loss_gen_avg = loss_gen_total / NUM_BATCH
            acc_avg = acc_total / NUM_BATCH

            metrics = self.eval_metrics()
            if print_every > 0 and (epoch % print_every == 0 or epoch == self.config.epochs - 1):
                print(
                    f"Epoch {epoch}: loss_sup={loss_sup_avg:.4f} "
                    f"loss_unsup={loss_unsup_avg:.4f} loss_gen={loss_gen_avg:.4f} "
                    f"train_acc={acc_avg:.4f} | "
                    f"test_acc={metrics['accuracy']:.4f} auc={metrics['auc']:.4f}"
                )
                sys.stdout.flush()

            self.logger.log_epoch(
                epoch,
                loss_sup=loss_sup_avg,
                loss_unsup=loss_unsup_avg,
                loss_gen=loss_gen_avg,
                train_acc=acc_avg,
                **metrics,
            )

        final_metrics = self.eval_metrics(save_predictions=True)
        self.save_model()
        self.logger.save_all()
        return final_metrics

    @torch.no_grad()
    def eval_metrics(self, save_predictions=False) -> dict:
        """Evaluate on test set.

        Returns:
            dict with accuracy, precision, recall, f1, auc
        """
        from sklearn.metrics import (
            accuracy_score,
            f1_score,
            precision_score,
            recall_score,
            roc_auc_score,
        )

        self.G.eval()
        self.D.eval()

        ids, f, y = self.dataset.test_batch()
        x = self.make_input(ids, f)
        y_np = y.numpy()

        output = self.D(x, cuda=self.config.cuda)
        pred = output.max(1)[1].cpu().numpy()

        # Probability for AUC (softmax over real classes)
        probs = F.softmax(output, dim=1).cpu().numpy()
        # For binary: probability of class 1
        if self.dataset.m == 2:
            y_prob = probs[:, 1]
        else:
            y_prob = probs

        acc = accuracy_score(y_np, pred)

        try:
            if self.dataset.m == 2:
                auc = roc_auc_score(y_np, y_prob)
            else:
                auc = roc_auc_score(y_np, probs, multi_class="ovr")
        except ValueError:
            auc = 0.0

        precision = precision_score(
            y_np, pred, average="binary" if self.dataset.m == 2 else "macro", zero_division=0
        )
        recall = recall_score(
            y_np, pred, average="binary" if self.dataset.m == 2 else "macro", zero_division=0
        )
        f1 = f1_score(
            y_np, pred, average="binary" if self.dataset.m == 2 else "macro", zero_division=0
        )

        if save_predictions:
            self.logger.log_prediction(
                y_np, pred, y_prob if isinstance(y_prob, np.ndarray) else probs
            )

        self.G.train()
        self.D.train()

        return {
            "accuracy": acc,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "auc": auc,
        }

    def save_model(self):
        """Save model state dicts."""
        os.makedirs(self.config.savedir, exist_ok=True)
        torch.save(self.G.state_dict(), os.path.join(self.config.savedir, "G_state.pt"))
        torch.save(self.D.state_dict(), os.path.join(self.config.savedir, "D_state.pt"))

    def load_model(self):
        """Load model state dicts."""
        self.G.load_state_dict(
            torch.load(
                os.path.join(self.config.savedir, "G_state.pt"),
                map_location=self.device,
                weights_only=True,
            )
        )
        self.D.load_state_dict(
            torch.load(
                os.path.join(self.config.savedir, "D_state.pt"),
                map_location=self.device,
                weights_only=True,
            )
        )
