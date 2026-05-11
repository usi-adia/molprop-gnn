"""Compound identifier to SMILES lookup pipeline.

Resolves compound names (including INCI nomenclature) to SMILES strings
using PubChem PUG-REST API with CIR (Chemical Identifier Resolver) as
fallback. Includes a manual override dictionary for common trade names
and INCI ingredients that automated lookups fail to resolve.

This module was originally developed for mapping kinase inhibitor library
identifiers (1,200+ compounds) to their SMILES representations for
featurization. It handles missing/ambiguous lookups gracefully and reports
coverage statistics.
"""

from __future__ import annotations

import csv
import json
import logging
import time
from pathlib import Path
from typing import Optional
from urllib.parse import quote

import requests

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Manual override dictionary for names that automated lookup fails on
# ---------------------------------------------------------------------------

# Common cosmetic / INCI ingredients with known SMILES
MANUAL_SMILES_DICT: dict[str, str] = {
    # Preservatives
    "phenoxyethanol": "OCCOc1ccccc1",
    "methylparaben": "COC(=O)c1ccc(O)cc1",
    "ethylparaben": "CCOC(=O)c1ccc(O)cc1",
    "propylparaben": "CCCOC(=O)c1ccc(O)cc1",
    "benzyl alcohol": "OCC1=CC=CC=C1",
    # Emollients / Humectants
    "glycerin": "OCC(O)CO",
    "propylene glycol": "CC(O)CO",
    "butylene glycol": "OCCCCO",
    "squalane": "CCCCCCCCCC(C)CCCCCCCCCC(C)CCCCC(C)C",
    # Surfactants
    "sodium lauryl sulfate": "CCCCCCCCCCCCOS(=O)(=O)[O-].[Na+]",
    "cocamidopropyl betaine": "CCCCCCCCCCCC(=O)NCCC[N+](C)(C)CC([O-])=O",
    # Active ingredients
    "niacinamide": "NC(=O)c1cccnc1",
    "salicylic acid": "OC(=O)c1ccccc1O",
    "hyaluronic acid": None,  # Polymer — no single SMILES
    "retinol": r"C\C(=C/CO)\C=C\C=C(/C)\C=C\C1=C(C)CCCC1(C)C",
    "ascorbic acid": "OCC(O)C1OC(=O)C(O)=C1O",
    "tocopherol": "CC1=C(O)C(C)=C2OC(CCCC(C)CCCC(C)CCCC(C)C)(C)CCC2=C1C",
    "caffeine": "Cn1c(=O)c2c(ncn2C)n(C)c1=O",
    # Acids
    "citric acid": "OC(=O)CC(O)(CC(O)=O)C(O)=O",
    "lactic acid": "CC(O)C(O)=O",
    "glycolic acid": "OCC(O)=O",
    # Bases
    "triethanolamine": "OCCN(CCO)CCO",
    "sodium hydroxide": "[Na+].[OH-]",
    # Thickeners
    "xanthan gum": None,  # Polysaccharide — no single SMILES
    "carbomer": None,  # Polymer — no single SMILES
    "cetyl alcohol": "CCCCCCCCCCCCCCCCO",
    "stearic acid": "CCCCCCCCCCCCCCCCCC(O)=O",
    "cetearyl alcohol": "CCCCCCCCCCCCCCCCO",  # Approximation (C16)
}

# Ingredient classes for items without SMILES
UNRESOLVABLE_CLASSES: dict[str, str] = {
    "hyaluronic acid": "polymer",
    "xanthan gum": "polymer",
    "carbomer": "polymer",
    "dimethicone": "polymer",
    "cyclomethicone": "mixture",
    "fragrance": "fragrance",
    "parfum": "fragrance",
    "ci 77891": "colorant",
    "titanium dioxide": "colorant",
}


# ---------------------------------------------------------------------------
# API-based lookup
# ---------------------------------------------------------------------------

def lookup_pubchem(name: str, max_retries: int = 3) -> Optional[str]:
    """Look up SMILES via PubChem PUG-REST API.

    Args:
        name: Compound name to search.
        max_retries: Number of retry attempts for transient failures.

    Returns:
        Canonical SMILES string, or None if lookup fails.
    """
    url = (
        f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/"
        f"{quote(name)}/property/CanonicalSMILES/JSON"
    )

    for attempt in range(max_retries):
        try:
            resp = requests.get(url, timeout=10)
            if resp.status_code == 200:
                data = resp.json()
                props = data.get("PropertyTable", {}).get("Properties", [])
                if props and "CanonicalSMILES" in props[0]:
                    return props[0]["CanonicalSMILES"]
            elif resp.status_code == 404:
                return None  # Not found — don't retry
            elif resp.status_code == 503:
                time.sleep(1.0 * (attempt + 1))  # Rate limit backoff
                continue
        except requests.RequestException:
            time.sleep(1.0 * (attempt + 1))
            continue

    return None


def lookup_cir(name: str) -> Optional[str]:
    """Look up SMILES via NCI Chemical Identifier Resolver (CIR).

    Fallback resolver for names that PubChem doesn't recognize.

    Args:
        name: Compound name to search.

    Returns:
        SMILES string, or None if lookup fails.
    """
    url = f"https://cactus.nci.nih.gov/chemical/structure/{quote(name)}/smiles"

    try:
        resp = requests.get(url, timeout=10)
        if resp.status_code == 200:
            smiles = resp.text.strip()
            if smiles and not smiles.startswith("<!"):
                return smiles
    except requests.RequestException:
        pass

    return None


# ---------------------------------------------------------------------------
# Unified resolution pipeline
# ---------------------------------------------------------------------------

def resolve_name_to_smiles(
    name: str,
    use_api: bool = True,
) -> tuple[Optional[str], str]:
    """Resolve an ingredient name to a SMILES string.

    Resolution order:
        1. Manual override dictionary
        2. PubChem PUG-REST API
        3. NCI Chemical Identifier Resolver (CIR)

    Args:
        name: Ingredient name (case-insensitive).
        use_api: Whether to attempt API lookups. Set to False for
            offline / testing use.

    Returns:
        Tuple of (smiles, source) where source is one of:
            "manual", "pubchem", "cir", "unresolvable", "not_found".
    """
    name_lower = name.strip().lower()

    # 1. Check manual dictionary
    if name_lower in MANUAL_SMILES_DICT:
        smiles = MANUAL_SMILES_DICT[name_lower]
        if smiles is not None:
            return smiles, "manual"
        return None, "unresolvable"  # Explicitly marked as no single SMILES

    # 2. Check unresolvable list
    if name_lower in UNRESOLVABLE_CLASSES:
        return None, "unresolvable"

    if not use_api:
        return None, "not_found"

    # 3. PubChem lookup
    smiles = lookup_pubchem(name)
    if smiles:
        return smiles, "pubchem"

    # 4. CIR fallback
    smiles = lookup_cir(name)
    if smiles:
        return smiles, "cir"

    return None, "not_found"


def resolve_ingredient_list(
    names: list[str],
    use_api: bool = True,
) -> dict[str, dict]:
    """Resolve a list of ingredient names to SMILES strings.

    Reports coverage statistics for the resolution process.

    Args:
        names: List of ingredient names.
        use_api: Whether to use API lookups.

    Returns:
        Dictionary mapping names to resolution results:
            ``{name: {"smiles": str|None, "source": str}}``
    """
    results: dict[str, dict] = {}
    sources: dict[str, int] = {
        "manual": 0,
        "pubchem": 0,
        "cir": 0,
        "unresolvable": 0,
        "not_found": 0,
    }

    for name in names:
        smiles, source = resolve_name_to_smiles(name, use_api=use_api)
        results[name] = {"smiles": smiles, "source": source}
        sources[source] += 1

    total = len(names)
    resolved = sources["manual"] + sources["pubchem"] + sources["cir"]

    logger.info(
        "SMILES resolution: %d/%d resolved (%.1f%%) | "
        "manual=%d, pubchem=%d, cir=%d, unresolvable=%d, not_found=%d",
        resolved,
        total,
        100 * resolved / total if total > 0 else 0,
        sources["manual"],
        sources["pubchem"],
        sources["cir"],
        sources["unresolvable"],
        sources["not_found"],
    )

    return results


def save_resolution_cache(results: dict[str, dict], filepath: str | Path) -> None:
    """Save SMILES resolution results to a JSON cache file.

    Args:
        results: Resolution results from ``resolve_ingredient_list``.
        filepath: Path to save the JSON cache.
    """
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    with open(filepath, "w") as f:
        json.dump(results, f, indent=2)
    logger.info("Saved resolution cache to %s (%d entries)", filepath, len(results))


def load_resolution_cache(filepath: str | Path) -> dict[str, dict]:
    """Load a SMILES resolution cache from a JSON file.

    Args:
        filepath: Path to the JSON cache file.

    Returns:
        Resolution results dictionary.
    """
    filepath = Path(filepath)
    if not filepath.exists():
        return {}
    with open(filepath) as f:
        return json.load(f)
