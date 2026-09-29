"""Credit package configurations and tier definitions for Stripe checkout."""

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional


@dataclass(frozen=True)
class CreditPackage:
    package_id: str
    name: str
    credit_amount: int
    price_cents: int
    currency: str = "usd"
    description: str = ""

    @property
    def price_display(self) -> str:
        return f"${self.price_cents / 100:.2f}"

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["price_display"] = self.price_display
        return data


# Canonical fixed credit tiers (Source of Truth)
CREDIT_PACKAGES: List[CreditPackage] = [
    CreditPackage(
        package_id="starter",
        name="Starter Pack",
        credit_amount=100,
        price_cents=500,  # $5.00
        currency="usd",
        description="100 inspection credits ($0.05 / inspection)",
    ),
    CreditPackage(
        package_id="standard",
        name="Standard Pack",
        credit_amount=500,
        price_cents=2000,  # $20.00
        currency="usd",
        description="500 inspection credits ($0.04 / inspection)",
    ),
    CreditPackage(
        package_id="bulk",
        name="Enterprise Bulk Pack",
        credit_amount=2000,
        price_cents=7000,  # $70.00
        currency="usd",
        description="2,000 inspection credits ($0.035 / inspection)",
    ),
]

_PACKAGES_BY_ID: Dict[str, CreditPackage] = {p.package_id: p for p in CREDIT_PACKAGES}


def get_credit_package(package_id: str) -> Optional[CreditPackage]:
    """Retrieve a credit package by its unique package_id."""
    return _PACKAGES_BY_ID.get(package_id.strip().lower()) if package_id else None


def list_credit_packages() -> List[CreditPackage]:
    """List all available purchase packages."""
    return CREDIT_PACKAGES
