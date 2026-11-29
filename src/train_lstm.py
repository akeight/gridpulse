import copy
import torch


def train_one_epoch(
    model,
    train_loader,
    optimizer,
    criterion,
    device,
    max_grad_norm=None
):
    model.train()
    total_loss = 0.0

    for X_batch, y_batch in train_loader:
        X_batch = X_batch.to(device)
        y_batch = y_batch.to(device)

        optimizer.zero_grad()

        predictions = model(X_batch)
        loss = criterion(predictions, y_batch)

        loss.backward()

        # Optional gradient clipping
        if max_grad_norm is not None:
            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=max_grad_norm
            )

        optimizer.step()

        total_loss += loss.item() * len(X_batch)

    return total_loss / len(train_loader.dataset)

def validate_one_epoch(model, val_loader, criterion, device):
    model.eval()
    total_loss = 0.0

    with torch.no_grad():
        for X_batch, y_batch in val_loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)

            predictions = model(X_batch)
            loss = criterion(predictions, y_batch)

            total_loss += loss.item() * len(X_batch)

    return total_loss / len(val_loader.dataset)

def fit_model(
    model,
    train_loader,
    val_loader,
    optimizer,
    criterion,
    device,
    max_epochs=50,
    patience=7,
    min_delta=1e-4,
    max_grad_norm=None
):
    best_val_loss = float("inf")
    best_epoch = 0
    best_model_state = None
    epochs_without_improvement = 0

    train_losses = []
    val_losses = []

    for epoch in range(max_epochs):

        train_loss = train_one_epoch(
            model, train_loader, optimizer, criterion, device, max_grad_norm=max_grad_norm
        )

        val_loss = validate_one_epoch(
            model, val_loader, criterion, device
        )

        train_losses.append(train_loss)
        val_losses.append(val_loss)

        print(
            f"Epoch {epoch + 1:02d} | "
            f"Train MSE: {train_loss:.5f} | "
            f"Val MSE: {val_loss:.5f}"
        )

        # Early stopping
        if val_loss < best_val_loss - min_delta:
            best_val_loss = val_loss
            best_epoch = epoch + 1
            best_model_state = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= patience:
            print(f"\nEarly stopping at epoch {epoch + 1}")
            break

    # Restore best model weights
    if best_model_state is not None:
        model.load_state_dict(best_model_state)

    print(f"\nBest epoch: {best_epoch}")
    print(f"Best validation MSE: {best_val_loss:.5f}")

    return {
        "train_losses": train_losses,
        "val_losses": val_losses,
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss
    }