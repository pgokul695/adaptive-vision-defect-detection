"""Stage 1 Product Category Classifier for multi-product industrial lines.

Note:
    In the initial phase, the pipeline is trained and evaluated on a single product
    category (e.g., 'bottle') at a time. This classifier will be implemented in future
    work to dynamically identify product categories on mixed assembly lines and route
    features to category-conditioned anomaly localization weights.
"""


class CategoryClassifier:
    """Multi-product line category classifier (Stage 1 stub)."""

    def __init__(self, *args, **kwargs) -> None:
        # TODO: Implement multi-class backbone for multi-product category identification.
        raise NotImplementedError(
            "CategoryClassifier is a stub for future multi-product line support. "
            "Currently, the pipeline operates under single-category conditioning via PRODUCT_CATEGORY."
        )

    def forward(self, x):
        """Classify input image into product category."""
        raise NotImplementedError("CategoryClassifier inference is not yet implemented.")
