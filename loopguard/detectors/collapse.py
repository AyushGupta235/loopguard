"""
Distributional collapse detector — Week 4.

Detects when synthetic training data converges toward high-probability outputs,
losing coverage of the distribution tails. The signal: shrinking semantic
coverage volume + rising intra-batch cosine similarity.

Uses a frozen sentence encoder to embed samples, then tracks:
  - Centroid shift from generation-0 baseline
  - Intra-batch cosine similarity variance (rising = collapsing)
  - Coverage volume estimate via PCA + convex hull approximation

Embedding snapshots are stored per generation for reuse by the circularity
detector (Week 6).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import NDArray


@dataclass
class CollapseResult:
    run_id: str
    generation: int
    centroid_shift: float         # L2 distance from generation-0 centroid
    similarity_variance: float    # intra-batch cosine sim variance (lower = collapsed)
    coverage_volume: float        # relative to generation-0 (1.0 = same, <1.0 = shrunk)
    flagged: bool
    recommendation: str = ""

    @property
    def severity(self) -> str:
        if self.coverage_volume > 0.7:
            return "ok"
        if self.coverage_volume > 0.4:
            return "warning"
        return "critical"


class CollapseDetector:
    """
    Detects distributional collapse via embedding-space metrics.

    Args:
        encoder_model: sentence-transformers model name. Default: all-MiniLM-L6-v2.
        pca_dims: Dimensions for coverage volume approximation. Default: 32.
        coverage_threshold: Coverage volume ratio below which to flag. Default: 0.5.
    """

    BASELINE_GENERATION = 0

    def __init__(
        self,
        encoder_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        pca_dims: int = 32,
        coverage_threshold: float = 0.5,
    ) -> None:
        self.encoder_model = encoder_model
        self.pca_dims = pca_dims
        self.coverage_threshold = coverage_threshold
        self._encoder = None
        self._baseline_centroid: NDArray | None = None
        self._baseline_volume: float | None = None

    def _get_encoder(self):
        if self._encoder is None:
            from sentence_transformers import SentenceTransformer
            self._encoder = SentenceTransformer(self.encoder_model)
        return self._encoder

    def embed(self, texts: list[str]) -> NDArray:
        encoder = self._get_encoder()
        return encoder.encode(texts, convert_to_numpy=True, show_progress_bar=False)

    def score(
        self, texts: list[str], run_id: str, generation: int
    ) -> CollapseResult:
        embeddings = self.embed(texts)

        centroid = embeddings.mean(axis=0)
        coverage_volume = self._approximate_coverage_volume(embeddings)
        similarity_variance = self._intra_batch_sim_variance(embeddings)

        if generation == self.BASELINE_GENERATION:
            self._baseline_centroid = centroid
            self._baseline_volume = coverage_volume

        centroid_shift = (
            float(np.linalg.norm(centroid - self._baseline_centroid))
            if self._baseline_centroid is not None
            else 0.0
        )
        relative_volume = (
            coverage_volume / self._baseline_volume
            if self._baseline_volume is not None and self._baseline_volume > 0
            else 1.0
        )

        flagged = relative_volume < self.coverage_threshold
        recommendation = self._recommend(relative_volume, centroid_shift, flagged)

        return CollapseResult(
            run_id=run_id,
            generation=generation,
            centroid_shift=centroid_shift,
            similarity_variance=similarity_variance,
            coverage_volume=relative_volume,
            flagged=flagged,
            recommendation=recommendation,
        )

    def _approximate_coverage_volume(self, embeddings: NDArray) -> float:
        """
        Estimate coverage volume via PCA variance product.

        True convex hull volume is intractable in high dims. We use the product
        of explained variances in the top PCA components as a proxy. Shrinking
        product = shrinking coverage.
        """
        from sklearn.decomposition import PCA

        n_components = min(self.pca_dims, embeddings.shape[0] - 1, embeddings.shape[1])
        if n_components < 2:
            return float(np.var(embeddings))

        pca = PCA(n_components=n_components)
        pca.fit(embeddings)
        # Product of explained variances (log space for numerical stability)
        log_volume = float(np.sum(np.log(pca.explained_variance_ + 1e-12)))
        return float(np.exp(log_volume / n_components))  # geometric mean

    def _intra_batch_sim_variance(self, embeddings: NDArray) -> float:
        """Variance of pairwise cosine similarities within the batch."""
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        normalized = embeddings / (norms + 1e-12)
        # Sample up to 500 pairs to keep this cheap
        n = min(len(normalized), 500)
        sample = normalized[:n]
        sim_matrix = sample @ sample.T
        upper = sim_matrix[np.triu_indices(n, k=1)]
        return float(np.var(upper))

    def _recommend(
        self, relative_volume: float, centroid_shift: float, flagged: bool
    ) -> str:
        if not flagged:
            return "Coverage volume within acceptable range."
        parts = [
            f"Semantic coverage has shrunk to {relative_volume:.1%} of baseline.",
        ]
        if centroid_shift > 0.1:
            parts.append(
                f"Distribution centroid has shifted {centroid_shift:.3f} from baseline "
                "— outputs are converging on a different region of the space."
            )
        parts.append(
            "Recommended actions: "
            "(1) inject diverse human-origin samples to restore coverage; "
            "(2) review prompt diversity in the agent generation step; "
            "(3) consider temperature/diversity parameters for the generating model."
        )
        return " ".join(parts)
