"""CrunchCo warehouse data (InterSystems "Holiday Rush" contest snapshot) and the queries the agent's tools run.

Pure Python over the CSVs in ./data, so the agent runs anywhere with no database.
"""
import collections
import csv
import datetime as dt
import os

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
# The contest dataset (MIT), pinned to one commit so every run sees the same snapshot.
SRC = ("https://raw.githubusercontent.com/isc-chlangle/sc-developer-contest-setup/"
       "90f15b90705043aab2cd79092db925acc3604a62/dataset/")
SHIP_WINDOW_DAYS = 21
WAREHOUSE = "LOC-WARE-001"


def _read(name):
    path = os.path.join(DATA, name + ".csv")
    if not os.path.exists(path):  # first run: download the snapshot
        import urllib.request
        os.makedirs(DATA, exist_ok=True)
        urllib.request.urlretrieve(SRC + name + ".csv", path)
    with open(path, newline="", encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


def _ts(v):
    if not v:
        return None
    return dt.datetime.fromisoformat(v if len(v) > 10 else v + " 00:00:00")


class Warehouse:
    def __init__(self, as_of="2026-12-14 08:00:00"):
        self.now = _ts(as_of)
        self.products = {r["ID"]: r for r in _read("products")}
        self.suppliers = {r["ID"]: r["Name"] for r in _read("suppliers")}
        self.customers = {r["ID"]: r["Name"] for r in _read("customers")}
        self.locations = {r["ID"]: r for r in _read("locations")}
        self.inventory = _read("productInventory")
        self.bom = collections.defaultdict(list)
        for r in _read("BOM"):
            if not r["SubstituteFor"]:
                self.bom[r["ProductId"]].append((r["ItemId"], float(r["Quantity"])))
        self.sales_orders = {r["ID"]: r for r in _read("salesOrders")}
        self.sales_lines = _read("salesOrderLines")
        self.supply_shipments = {r["ID"]: r for r in _read("supplyShipments")}
        self.supply_lines = _read("supplyShipmentLines")

    # ---------- helpers ----------
    def name(self, pid):
        return self.products.get(pid, {}).get("Name", pid)

    def resolve_item(self, text):
        """Item id (PART004) or any part of a name (gingerbread cookies) -> list of matching ids."""
        t = (text or "").strip().lower()
        if not t:
            return []
        exact = [p for p in self.products if p.lower() == t]
        if exact:
            return exact
        return [p for p, r in self.products.items() if t in r["Name"].lower()]

    def days(self, a, b):
        return round((a - b).total_seconds() / 86400, 1)

    # ---------- stock ----------
    def lots(self, pid=None):
        out = []
        for r in self.inventory:
            if pid and r["ProductId"] != pid:
                continue
            e = _ts(r["ExpirationDate"])
            d = self.days(e, self.now) if e else None
            status = "expired" if d is not None and d < 0 else "too close to ship" if d is not None and d < SHIP_WINDOW_DAYS else "good"
            out.append({"item": r["ProductId"], "name": self.name(r["ProductId"]), "lot": "LOT-" + r["id"][:8].upper(),
                        "quantity": float(r["Quantity"]), "expires": r["ExpirationDate"], "daysLeft": d, "status": status})
        return sorted(out, key=lambda l: l["expires"] or "")

    def shippable(self):
        c = collections.Counter()
        for l in self.lots():
            if l["status"] == "good":
                c[l["item"]] += l["quantity"]
        return c

    # ---------- orders ----------
    def open_order_lines(self):
        out = []
        for l in self.sales_lines:
            o = self.sales_orders.get(l["OrderId"])
            if not o or o["Status"] not in ("Open", "PartialShip"):
                continue
            c = _ts(o["CommittedShipDate"])
            out.append({"order": o["ID"], "store": self.customers.get(o["CustomerId"], o["CustomerId"]),
                        "basket": l["ProductId"], "basketName": self.name(l["ProductId"]), "units": float(l["Quantity"]),
                        "committedShip": o["CommittedShipDate"], "orderValue": float(o["OrderValue"] or 0),
                        "late": bool(c and c.date() < self.now.date()),
                        "dueThisWeek": bool(c and self.now.date() <= c.date() < (self.now + dt.timedelta(days=7)).date()),
                        "daysLate": self.days(self.now, c) if c else None})
        return out

    def part_demand(self):
        """Parts needed for late + this week's store orders, exploded through the bill of materials."""
        need, baskets = collections.Counter(), collections.defaultdict(set)
        for l in self.open_order_lines():
            if l["late"] or l["dueThisWeek"]:
                for item, per in self.bom.get(l["basket"], []):
                    need[item] += per * l["units"]
                    baskets[item].add(l["basketName"])
        return need, baskets

    def inbound(self, pid=None):
        out = []
        for l in self.supply_lines:
            s = self.supply_shipments.get(l["ShipmentId"])
            if not s or s["DeliveryDate"] or (pid and l["ProductId"] != pid):
                continue
            eta, com = _ts(s["ETA"]), _ts(s["CommittedDeliveryDate"])
            flag = "overdue" if eta and eta < self.now else "will be late" if eta and com and eta > com else "on track"
            out.append({"shipment": s["ID"], "item": l["ProductId"], "name": self.name(l["ProductId"]),
                        "supplier": self.suppliers.get(s["SupplierId"], s["SupplierId"]), "quantity": float(l["Quantity"]),
                        "eta": s["ETA"][:10], "committed": s["CommittedDeliveryDate"][:10], "flag": flag,
                        "daysPastEta": self.days(self.now, eta) if flag == "overdue" else 0})
        return out

    def supplier_scorecard(self):
        sc = collections.defaultdict(lambda: {"delivered": 0, "onTime": 0, "daysLate": 0.0})
        for s in self.supply_shipments.values():
            if s["DeliveryDate"]:
                d, c = _ts(s["DeliveryDate"]), _ts(s["CommittedDeliveryDate"])
                r = sc[self.suppliers.get(s["SupplierId"], s["SupplierId"])]
                r["delivered"] += 1
                if d <= c:
                    r["onTime"] += 1
                else:
                    r["daysLate"] += (d - c).total_seconds() / 86400
        return sorted([{"supplier": k, "onTimePct": round(100 * v["onTime"] / v["delivered"]), "delivered": v["delivered"],
                        "avgDaysLate": round(v["daysLate"] / max(1, v["delivered"] - v["onTime"]), 1)} for k, v in sc.items()],
                      key=lambda r: r["onTimePct"])
