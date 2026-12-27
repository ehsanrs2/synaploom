"""B02 CPU reference for unnormalized squared-Euclidean nearest class means."""
import torch


class StreamingNCM:
    """Accumulate each supplied row once, with no task IDs or replay buffer.

    Class IDs index the full output space. Unseen classes have score -inf.
    Tied predictions prefer the smallest observed class ID.
    """

    def __init__(self, num_classes: int, feature_dim: int):
        if any(type(n) is not int or n <= 0 for n in (num_classes, feature_dim)):
            raise ValueError("positive integer dimensions required")
        self._sums = torch.zeros(num_classes, feature_dim, dtype=torch.float64, device="cpu")
        self._counts = torch.zeros(num_classes, dtype=torch.int64, device="cpu")

    @property
    def state_bytes(self) -> int:
        """Persistent tensor payload including unseen rows, excluding temporary workspace."""
        return sum(t.numel() * t.element_size() for t in (self._sums, self._counts))

    def _features(self, x: torch.Tensor) -> torch.Tensor:
        if (not isinstance(x, torch.Tensor) or x.device.type != "cpu"
                or x.layout != torch.strided or not x.is_floating_point()
                or x.ndim != 2 or not len(x) or x.shape[1] != self._sums.shape[1]):
            raise ValueError("expected nonempty CPU floating feature matrix")
        x = x.to(torch.float64)
        if not torch.isfinite(x).all():
            raise ValueError("nonfinite features")
        return x

    @torch.no_grad()
    def update(self, x: torch.Tensor, labels: torch.Tensor) -> None:
        x = self._features(x)
        if (not isinstance(labels, torch.Tensor) or labels.device.type != "cpu"
                or labels.layout != torch.strided or labels.dtype != torch.long
                or labels.shape != (len(x),) or (labels < 0).any()
                or (labels >= len(self._counts)).any()):
            raise ValueError("expected aligned in-range CPU int64 class IDs")
        sums = self._sums.index_add(0, labels, x)
        counts = self._counts + torch.bincount(labels, minlength=len(self._counts))
        if not torch.isfinite(sums).all() or (counts < self._counts).any():
            raise OverflowError("class statistic overflow")
        self._sums, self._counts = sums, counts

    @torch.no_grad()
    def scores(self, x: torch.Tensor) -> torch.Tensor:
        x = self._features(x)
        seen = self._counts > 0
        if not seen.any():
            raise ValueError("no observed classes")
        means = self._sums[seen] / self._counts[seen, None]
        distances = torch.cdist(x, means, compute_mode="donot_use_mm_for_euclid_dist").square_()
        if not torch.isfinite(distances).all():
            raise OverflowError("distance overflow")
        scores = x.new_full((len(x), len(seen)), -torch.inf)
        scores[:, seen] = -distances
        return scores

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        return self.scores(x).argmax(dim=1)
