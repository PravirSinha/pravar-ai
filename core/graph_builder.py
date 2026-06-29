import networkx as nx
from config import EXPOSURE_THRESHOLD_PCT
from core.data_loader import DataLoader


class GraphBuilder:
    def __init__(self, data_loader: DataLoader):
        self._dl = data_loader
        self.graph = nx.DiGraph()
        self._build_graph()

    # ------------------------------------------------------------------
    # Graph construction
    # ------------------------------------------------------------------

    def _build_graph(self):
        # Fund nodes + sector → fund edges
        for fund_id, fund in self._dl.fund_map.items():
            fund_node = f"fund_{fund_id}"
            self.graph.add_node(fund_node, type="fund", **fund)
            for sector in fund["primary_sectors"]:
                sector_node = f"sector_{sector.lower().replace(' ', '_')}"
                self.graph.add_node(sector_node, type="sector", label=sector)
                self.graph.add_edge(
                    sector_node, fund_node, type="sector_contains_fund"
                )

        # Investor nodes + fund → investor edges
        for investor_id, investor in self._dl.investor_map.items():
            investor_node = f"investor_{investor_id}"
            self.graph.add_node(
                investor_node,
                type="investor",
                investor_id=investor_id,
                name=investor["name"],
                risk_profile=investor["risk_profile"],
                age=investor["age"],
                life_stage=investor["life_stage"],
                portfolio_value_inr=investor["portfolio_value_inr"],
            )
            for holding in investor["holdings"]:
                fund_node = f"fund_{holding['fund_id']}"
                if self.graph.has_node(fund_node):
                    self.graph.add_edge(
                        fund_node,
                        investor_node,
                        type="fund_held_by_investor",
                        weight=holding["weight_pct"],
                        fund_name=holding["fund_name"],
                        current_value_inr=holding["current_value_inr"],
                    )

    # ------------------------------------------------------------------
    # Query helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _sector_node(sector: str) -> str:
        return f"sector_{sector.lower().replace(' ', '_')}"

    def get_funds_in_sectors(self, sectors: list[str]) -> list[str]:
        """Return fund_ids that belong to any of the given sectors."""
        fund_ids = set()
        for sector in sectors:
            sector_node = self._sector_node(sector)
            if not self.graph.has_node(sector_node):
                continue
            for _, fund_node in self.graph.out_edges(sector_node):
                node_data = self.graph.nodes[fund_node]
                if node_data.get("type") == "fund":
                    fund_ids.add(node_data["fund_id"])
        return list(fund_ids)

    def get_investors_holding_funds(self, fund_ids: list[str]) -> list[dict]:
        """
        For each fund_id find all investors holding it.
        Aggregate per investor: deduplicated affected_fund_ids, summed weight_pct.
        """
        investor_agg: dict[str, dict] = {}
        for fund_id in fund_ids:
            fund_node = f"fund_{fund_id}"
            if not self.graph.has_node(fund_node):
                continue
            for _, investor_node in self.graph.out_edges(fund_node):
                edge_data = self.graph.edges[fund_node, investor_node]
                if edge_data.get("type") != "fund_held_by_investor":
                    continue
                inv_data = self.graph.nodes[investor_node]
                investor_id = inv_data.get("investor_id")
                if not investor_id:
                    continue
                weight = edge_data.get("weight", 0.0)
                if investor_id not in investor_agg:
                    investor_agg[investor_id] = {
                        "investor_id": investor_id,
                        "affected_fund_ids": [],
                        "total_exposure_pct": 0.0,
                    }
                if fund_id not in investor_agg[investor_id]["affected_fund_ids"]:
                    investor_agg[investor_id]["affected_fund_ids"].append(fund_id)
                investor_agg[investor_id]["total_exposure_pct"] += weight
        return list(investor_agg.values())

    def get_investor_exposure(
        self,
        investor_id: str,
        sectors: list[str],
        direct_sectors: list[str] = None,
        second_order_sectors: list[str] = None,
    ) -> dict:
        """
        For a specific investor, compute total exposure to given sectors.

        Exposure is proportional: a fund with N primary sectors where M sectors
        match the query contributes (M/N) × weight_pct rather than the full
        weight_pct.  This prevents broad diversified funds from inflating
        exposure the same as pure sectoral funds.

        Each holding is tagged as "direct" or "second_order" based on whether
        its overlapping sectors appear in direct_sectors or second_order_sectors.
        """
        fund_ids_in_sectors = set(self.get_funds_in_sectors(sectors))
        investor = self._dl.get_investor(investor_id)
        affected = []
        total_exposure = 0.0
        sectors_set = set(sectors)
        direct_set = set(direct_sectors or sectors)
        second_set = set(second_order_sectors or [])
        for holding in investor["holdings"]:
            fund_id = holding["fund_id"]
            if fund_id not in fund_ids_in_sectors:
                continue
            fund_sectors = holding["primary_sectors"]
            overlap = list(set(fund_sectors).intersection(sectors_set))
            if not overlap:
                continue
            proportion = len(overlap) / max(len(fund_sectors), 1)
            weighted = holding["weight_pct"] * proportion
            has_direct = any(s in direct_set for s in fund_sectors)
            has_second_order = any(s in second_set for s in fund_sectors)
            if has_direct:
                impact_type = "direct"
            elif has_second_order:
                impact_type = "second_order"
            else:
                impact_type = "direct"
            affected.append(
                {
                    "fund_id": fund_id,
                    "fund_name": holding["fund_name"],
                    "weight_pct": holding["weight_pct"],
                    "current_value_inr": holding.get("current_value_inr"),
                    "weighted_exposure_pct": round(weighted, 2),
                    "sector_overlap": overlap,
                    "impact_type": impact_type,
                }
            )
            total_exposure += weighted
        return {
            "exposure_pct": round(min(total_exposure, 100.0), 2),
            "affected_holdings": affected,
        }

    def get_full_impact(
        self,
        sectors: list[str],
        direct_sectors: list[str] = None,
        second_order_sectors: list[str] = None,
    ) -> list[dict]:
        """
        Return all investors above EXPOSURE_THRESHOLD_PCT for given sectors,
        sorted by exposure_pct descending, with full profile and holding detail.
        """
        fund_ids = self.get_funds_in_sectors(sectors)
        investor_summaries = self.get_investors_holding_funds(fund_ids)

        results = []
        for summary in investor_summaries:
            investor_id = summary["investor_id"]
            if investor_id not in self._dl.investor_map:
                continue
            exposure_detail = self.get_investor_exposure(
                investor_id,
                sectors,
                direct_sectors=direct_sectors,
                second_order_sectors=second_order_sectors,
            )
            exposure_pct = exposure_detail["exposure_pct"]
            if exposure_pct < EXPOSURE_THRESHOLD_PCT:
                continue
            investor = self._dl.investor_map[investor_id]
            results.append(
                {
                    "investor_id": investor_id,
                    "name": investor["name"],
                    "risk_profile": investor["risk_profile"],
                    "age": investor["age"],
                    "life_stage": investor["life_stage"],
                    "portfolio_value_inr": investor["portfolio_value_inr"],
                    "exposure_pct": exposure_pct,
                    "affected_holdings": exposure_detail["affected_holdings"],
                }
            )

        results.sort(key=lambda x: x["exposure_pct"], reverse=True)
        return results
