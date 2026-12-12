"""The agent's tools, in two versions.

v1 is how I first wrote them: thin wrappers around the data, which hand the model raw rows and expect exact ids.
v2 is what the Sentry traces told me to build instead: aggregated answers, name lookup, short results.
"""
import json

MAX_RESULT_CHARS = 2500  # v2: cap what goes back into the model's context


class ToolError(Exception):
    pass


def _short(obj):
    s = json.dumps(obj, default=str)
    if len(s) > MAX_RESULT_CHARS:
        s = s[:MAX_RESULT_CHARS] + '..."(truncated)"'
    return s


# ---------------------------------------------------------------- v1
def v1_tools(wh):
    def list_open_orders():
        return json.dumps(wh.open_order_lines(), default=str)  # every open order line, ~700 rows

    def list_inventory():
        return json.dumps(wh.lots(), default=str)

    def list_inbound_shipments():
        return json.dumps(wh.inbound(), default=str)

    def get_lot(item_id):
        if item_id not in wh.products:
            raise ToolError("unknown item_id %r" % item_id)
        good = [l for l in wh.lots(item_id) if l["status"] == "good"]
        return json.dumps(good[0] if good else None)

    specs = [
        ("list_open_orders", "List all open store order lines.", {}, list_open_orders),
        ("list_inventory", "List all inventory lots in the warehouse.", {}, list_inventory),
        ("list_inbound_shipments", "List all supplier shipments that have not arrived yet.", {}, list_inbound_shipments),
        ("get_lot", "Get the lot to pick for an item.", {"item_id": {"type": "string", "description": "Item id"}}, get_lot),
    ]
    return specs


# ---------------------------------------------------------------- v2
def v2_tools(wh):
    def _one_item(text):
        ids = wh.resolve_item(text)
        if not ids:
            raise ToolError('no item matches "%s". Item ids look like PART004; names like "gingerbread cookies" also work.' % text)
        if len(ids) > 1:
            raise ToolError('"%s" matches several items, pick one: %s' % (text, ", ".join("%s (%s)" % (i, wh.name(i)) for i in ids)))
        return ids[0]

    def find_short_parts():
        need, baskets = wh.part_demand()
        good = wh.shippable()
        rows = []
        for item, n in need.items():
            if n > good[item]:
                inb = [s for s in wh.inbound(item) if s["flag"] != "on track"]
                worst = max(inb, key=lambda s: s["daysPastEta"], default=None)
                rows.append({"item": item, "name": wh.name(item), "needed": n, "goodStock": good[item], "short": n - good[item],
                             "baskets": sorted(baskets[item]), "lateTrucks": len(inb), "unitsOnLateTrucks": sum(s["quantity"] for s in inb),
                             "worstSupplier": worst and worst["supplier"], "worstDaysPastEta": worst and worst["daysPastEta"]})
        return _short(sorted(rows, key=lambda r: -r["short"]))

    def inbound_for_part(item):
        pid = _one_item(item)
        by = {}
        for s in wh.inbound(pid):
            b = by.setdefault(s["supplier"], {"supplier": s["supplier"], "units": 0, "trucks": 0, "earliestEta": s["eta"], "worstFlag": "on track", "daysPastEta": 0})
            b["units"] += s["quantity"]; b["trucks"] += 1
            b["earliestEta"] = min(b["earliestEta"], s["eta"])
            if s["flag"] == "overdue" or (s["flag"] == "will be late" and b["worstFlag"] == "on track"):
                b["worstFlag"] = s["flag"]
            b["daysPastEta"] = max(b["daysPastEta"], s["daysPastEta"])
        return _short({"item": pid, "name": wh.name(pid), "suppliers": sorted(by.values(), key=lambda b: -b["daysPastEta"])})

    def late_orders_summary():
        lines = [l for l in wh.open_order_lines() if l["late"]]
        orders = {l["order"] for l in lines}
        by_store = {}
        for l in lines:
            s = by_store.setdefault(l["store"], {"store": l["store"], "orders": set(), "oldestDaysLate": 0})
            s["orders"].add(l["order"]); s["oldestDaysLate"] = max(s["oldestDaysLate"], l["daysLate"])
        stores = sorted(({"store": k, "lateOrders": len(v["orders"]), "oldestDaysLate": v["oldestDaysLate"]} for k, v in by_store.items()),
                        key=lambda s: -s["lateOrders"])
        return _short({"lateOrders": len(orders), "lateBasketUnits": sum(l["units"] for l in lines), "byStore": stores[:5]})

    def next_good_lot(item):
        pid = _one_item(item)
        lots = wh.lots(pid)
        good = [l for l in lots if l["status"] == "good"]
        skipped = [{"lot": l["lot"], "quantity": l["quantity"], "why": l["status"]} for l in lots if l["status"] != "good"]
        return _short({"item": pid, "name": wh.name(pid), "pick": good[0] if good else None, "skipped": skipped,
                       "rule": "skip expired lots and lots that expire within 21 days"})

    def supplier_scorecard():
        return _short(wh.supplier_scorecard())

    item_arg = {"item": {"type": "string", "description": 'Item id like PART004 or a name like "gingerbread cookies"'}}
    return [
        ("find_short_parts", "Parts that store orders (late + due this week) need more of than there is good stock, "
                             "with the late supplier trucks carrying them. Start here for 'what is holding orders back'.", {}, find_short_parts),
        ("inbound_for_part", "Supplier trucks on the way for one part, grouped by supplier, with how late they are.", item_arg, inbound_for_part),
        ("late_orders_summary", "How many store orders are late, and which stores wait longest.", {}, late_orders_summary),
        ("next_good_lot", "Which lot the packers should take for an item: first lot that is not expired and does not expire "
                          "within 21 days.", item_arg, next_good_lot),
        ("supplier_scorecard", "On-time delivery rate by supplier.", {}, supplier_scorecard),
    ]


# ---------------------------------------------------------------- v5
def v5_tools(wh):
    """v5: v4's trace showed the model had the right facts but ranked them by what Sam asked about, not by
    urgency. So the ranking moves into code: monday_priorities returns the to-do list already in order, and the
    model only has to word it and add the lot."""
    specs = v2_tools(wh)
    funcs = {n: f for n, _, _, f in specs}

    def monday_priorities():
        short = json.loads(funcs["find_short_parts"]())
        late = json.loads(funcs["late_orders_summary"]())
        todo = []
        for r in short:
            todo.append("Call %s about %s: short %d units, blocks %s." % (
                r["worstSupplier"], r["name"], r["short"], ", ".join(r["baskets"])))
        stores = ", ".join("%s (%d late)" % (s["store"], s["lateOrders"]) for s in late["byStore"][:3])
        todo.append("Ship the late store orders that good stock covers: %d orders are late, oldest at %s." % (late["lateOrders"], stores))
        return _short({"todo_in_order": todo})

    return [("monday_priorities", "Sam's Monday to-do list, already ranked by urgency (shortages first, then late orders). "
             "Call this first.", {}, monday_priorities)] + [s for s in specs if s[0] in ("next_good_lot", "inbound_for_part")]


def schemas(specs):
    return [{"type": "function", "function": {"name": n, "description": d,
                                               "parameters": {"type": "object", "properties": p, "required": list(p)}}}
            for n, d, p, _ in specs]
