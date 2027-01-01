import torch

class AudioPredictor:

    def __init__(self, device: torch.device):
        self.device = device

    def predict(self, model, loader, class_names=None):
        predictions = []

        with torch.no_grad():
            for x, _ in loader:
                x = x.to(self.device)
                logits = model(x)

                predictions.extend(
                    logits.argmax(dim=1).cpu().tolist()
                )

        ckpt_names = getattr(model, "_checkpoint_class_names", None)

        if (
            ckpt_names is not None
            and class_names is not None
            and list(ckpt_names) != list(class_names)
        ):
            name_to_idx = {
                name: i for i, name in enumerate(class_names)
            }

            predictions = [
                name_to_idx.get(ckpt_names[p], p)
                if 0 <= p < len(ckpt_names)
                else p
                for p in predictions
            ]

        return predictions