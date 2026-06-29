import logging
import pandas as pd
from config import (
    PORTFOLIOS_PATH, CATALOGUE_PATH,
    RISK_ORDER, RISK_PROFILE_CEILING,
)

logger = logging.getLogger(__name__)


class DataLoader:
    # Maps CSV-specific sector labels to canonical KNOWN_SECTORS names so that
    # graph nodes and LLM-generated sector queries always refer to the same strings.
    _SECTOR_ALIASES: dict[str, str] = {
        # Information Technology — CSV uses granular sub-labels
        "IT": "Information Technology",
        "IT Services": "Information Technology",
        "Software": "Information Technology",
        # Financial Services sub-sectors used in pure-banking/NBFC fund catalogues
        "Private Banks": "Financial Services",
        "NBFCs": "Financial Services",
        "Insurance": "Financial Services",
        # Infrastructure sub-sectors
        "Construction": "Infrastructure",
        "Power": "Infrastructure",
        # Healthcare sub-sector
        "Hospitals": "Healthcare",
        # Government Securities sub-type (state bonds)
        "State Development Loans": "Government Securities",
    }

    def __init__(self):
        self._portfolios_df = pd.read_csv(PORTFOLIOS_PATH)
        self._catalogue_df = pd.read_csv(CATALOGUE_PATH)

        # Parse primary_sectors from comma-separated string to list
        self._catalogue_df["primary_sectors"] = self._catalogue_df[
            "primary_sectors"
        ].apply(self._parse_sectors)
        self._portfolios_df["primary_sectors"] = self._portfolios_df.get(
            "primary_sectors", pd.Series([""] * len(self._portfolios_df))
        ).apply(self._parse_sectors)

        self.fund_map = self._build_fund_map()
        self.investor_map = self._build_investor_map()
        self._validate()

    # ------------------------------------------------------------------
    # Parsing helpers
    # ------------------------------------------------------------------

    @classmethod
    def _parse_sectors(cls, value) -> list[str]:
        if pd.isna(value) or str(value).strip() == "":
            return []
        raw = [s.strip() for s in str(value).split(",") if s.strip()]
        # Normalise to KNOWN_SECTORS names and deduplicate (preserving order).
        # e.g. "Private Banks, NBFCs, Insurance" → ["Financial Services"]
        seen: set[str] = set()
        result: list[str] = []
        for s in raw:
            canonical = cls._SECTOR_ALIASES.get(s, s)
            if canonical not in seen:
                seen.add(canonical)
                result.append(canonical)
        return result

    # ------------------------------------------------------------------
    # Build maps
    # ------------------------------------------------------------------

    def _build_fund_map(self) -> dict:
        fund_map = {}
        for _, row in self._catalogue_df.iterrows():
            fund_id = row["fund_id"]
            fund_map[fund_id] = {
                "fund_id": fund_id,
                "fund_name": row["fund_name"],
                "amc": row["amc"],
                "category": row["category"],
                "sub_category": row["sub_category"],
                "plan": row["plan"],
                "option": row["option"],
                "benchmark": row["benchmark"],
                "risk_grade": row["risk_grade"],
                "expense_ratio_pct": row["expense_ratio_pct"],
                "aum_cr": row["aum_cr"],
                "min_sip_inr": row["min_sip_inr"],
                "min_lumpsum_inr": row["min_lumpsum_inr"],
                "exit_load": row["exit_load"],
                "primary_sectors": row["primary_sectors"],
            }
        return fund_map

    def _build_investor_map(self) -> dict:
        investor_map = {}
        # Group portfolio rows by investor
        for investor_id, group in self._portfolios_df.groupby("investor_id"):
            first_row = group.iloc[0]
            holdings = []
            for _, holding_row in group.iterrows():
                fund_id = holding_row["fund_id"]
                fund_info = self.fund_map.get(fund_id, {})
                holdings.append(
                    {
                        "fund_id": fund_id,
                        "fund_name": holding_row["fund_name"],
                        "current_value_inr": float(holding_row["current_value_inr"]),
                        "units": float(holding_row["units"]),
                        "weight_pct": float(holding_row["weight_pct"]),
                        "primary_sectors": fund_info.get("primary_sectors", []),
                        "category": fund_info.get("category", ""),
                        "sub_category": fund_info.get("sub_category", ""),
                    }
                )
            investor_map[investor_id] = {
                "investor_id": investor_id,
                "name": first_row["name"],
                "risk_profile": first_row["risk_profile"],
                "age": int(first_row["age"]),
                "life_stage": first_row["life_stage"],
                "portfolio_value_inr": float(first_row["portfolio_value_inr"]),
                "holdings": holdings,
            }
        return investor_map

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    def _validate(self):
        catalogue_ids = set(self.fund_map.keys())
        portfolio_ids = set(self._portfolios_df["fund_id"].unique())
        missing = portfolio_ids - catalogue_ids
        if missing:
            logger.warning(
                "Fund IDs in portfolios not found in catalogue: %s", missing
            )

    # ------------------------------------------------------------------
    # Public accessors
    # ------------------------------------------------------------------

    def get_investor(self, investor_id: str) -> dict:
        if investor_id not in self.investor_map:
            raise KeyError(f"Investor '{investor_id}' not found.")
        return self.investor_map[investor_id]

    def get_fund(self, fund_id: str) -> dict:
        if fund_id not in self.fund_map:
            raise KeyError(f"Fund '{fund_id}' not found.")
        return self.fund_map[fund_id]

    def get_all_investors(self) -> list[dict]:
        return list(self.investor_map.values())

    def filter_products(self, risk_profile: str, sectors: list[str]) -> list[dict]:
        """
        Return funds where:
          a) fund risk_grade <= ceiling for investor's risk_profile
          b) at least one sector overlaps with given sectors
        """
        ceiling = RISK_PROFILE_CEILING.get(risk_profile, "Very High")
        max_score = RISK_ORDER.get(ceiling, 5)
        sectors_set = set(sectors)
        eligible = []
        for fund in self.fund_map.values():
            fund_score = RISK_ORDER.get(fund["risk_grade"], 5)
            if fund_score > max_score:
                continue
            if sectors_set and not sectors_set.intersection(fund["primary_sectors"]):
                continue
            eligible.append(fund)
        return eligible
