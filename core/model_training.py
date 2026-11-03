import math

import torch
from core.data_augmentation import NoAugmentation
from sim_clr.loss import SimCLRLoss
from sim_clr.optim import get_optimizer_for_dataset
from sim_clr.training import adjust_learning_rate

no_augment = NoAugmentation()

def train_supervised(model, optimizer, loss, train_dataloader, val_dataloader,
                     epochs, device, debug_logger, round_id, early_stop,
                     da_prob=0.0, da_methods=None,
                     validation_interval=1):
    for e in range(epochs):
        model.train()
        training_loss = 0.0
        ssl_loss = 0.0
        for i, (batch_x, batch_y) in enumerate(train_dataloader):
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            optimizer.zero_grad()
            if da_prob > 0 and torch.rand(1).item() < da_prob:
                augment_id = torch.randint(0, len(da_methods), (1,)).item()
                loss_value = da_methods[augment_id].train_batch(batch_x, batch_y, model, loss)
            else:
                loss_value = no_augment.train_batch(batch_x, batch_y, model, loss)
            loss_value.backward()
            optimizer.step()
            training_loss += loss_value.detach().cpu().sum().item()
            # if self.semi_supervised is not None:
            #     ssl_loss += self.semi_supervised.train_batch(self.ssl_dataloader, self.ssl_model, self.ssl_optimizer, 3)
        if debug_logger is not None:
            debug_logger.add_scalar(f"training_loss/round_{round_id}", training_loss, e)

        # early stopping on validation
        if epochs % validation_interval == 0:
            with torch.no_grad():
                model.eval()
                loss_sum = 0.0
                for batch_x, batch_y in val_dataloader:
                    batch_x = batch_x.to(device)
                    batch_y = batch_y.to(device)
                    yHat = model(batch_x)
                    class_loss = loss(yHat, torch.argmax(batch_y.long(), dim=1))
                    loss_sum += class_loss.detach().cpu().item()

                if debug_logger is not None:
                    debug_logger.add_scalar(f"validation_loss/round_{round_id}", loss_sum, e)
                if early_stop.check_stop(loss_sum):
                    break
        return loss_sum


# Ablation Study with fixed methods
def train_jointly(model, optimizer, loss, train_dataloader, val_dataloader,
                  unlabeled_dataloader, ssl_model, temperature,
                  epochs, device, max_interactions, debug_logger, round_id, early_stop,
                  da_prob=0.0, da_methods=None,
                  validation_interval=1):
    sim_clr_loss_fn = SimCLRLoss(temperature)
    # eta_min = 0.5 * (0.1 ** 3)
    eta_min = 0.1
    eta_max = 1.0
    lambda_ = eta_min + (eta_max - eta_min) * (1 + math.cos(math.pi * round_id / max_interactions)) / 2
    # lambda_ = 0.5

    sim_clr_data = iter(unlabeled_dataloader)
    for e in range(epochs):
        model.train()
        training_loss = 0.0
        ssl_loss = 0.0
        for i, (batch_x, batch_y) in enumerate(train_dataloader):
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            optimizer.zero_grad()
            if da_prob > 0 and len(da_methods) > 0 and torch.rand(1).item() < da_prob:
                augment_id = torch.randint(0, len(da_methods), (1,)).item()
                method = da_methods[augment_id]
                supervised_loss = method.train_batch(batch_x, batch_y, model, loss)
            else:
                supervised_loss = no_augment.train_batch(batch_x, batch_y, model, loss)

            # SSL
            try:
                batch = next(sim_clr_data)
            except StopIteration:
                sim_clr_data = iter(unlabeled_dataloader)
                batch = next(sim_clr_data)
            images = batch['image']
            images_augmented = batch['image_augmented']
            if len(images.size()) == 4:
                b, c, h, w = images.size()
                input_ = torch.cat([images.unsqueeze(1), images_augmented.unsqueeze(1)], dim=1)
                input_ = input_.view(-1, c, h, w)
            elif len(images.size()) == 2:
                input_ = torch.cat([images.unsqueeze(1), images_augmented.unsqueeze(1)], dim=1)
                input_ = input_.view(-1, images.size(-1))
            else:
                raise NotImplementedError
            input_ = input_.to(device, non_blocking=True)
            # targets = batch['target'].to(device, non_blocking=True)

            output = ssl_model(input_).view(images.size(0), 2, -1)
            contrastive_loss = sim_clr_loss_fn(output)

            # supervised_loss /= len(batch_x) # needs LR adjustment
            # contrastive_loss /= images.size(0)
            joint_loss = (1-lambda_) * supervised_loss + lambda_ * contrastive_loss
            joint_loss.backward()
            optimizer.step()
            training_loss += joint_loss.detach().cpu().sum().item()
        if debug_logger is not None:
            debug_logger.add_scalar(f"training_loss/round_{round_id}", training_loss, e)

        # early stopping on validation
        if epochs % validation_interval == 0:
            with torch.no_grad():
                model.eval()
                loss_sum = 0.0
                for batch_x, batch_y in val_dataloader:
                    batch_x = batch_x.to(device)
                    batch_y = batch_y.to(device)
                    yHat = model(batch_x)
                    class_loss = loss(yHat, torch.argmax(batch_y.long(), dim=1))
                    loss_sum += class_loss.detach().cpu().item()
                if debug_logger is not None:
                    debug_logger.add_scalar(f"validation_loss/round_{round_id}", loss_sum, e)
                if early_stop.check_stop(loss_sum):
                    break
    return loss_sum
