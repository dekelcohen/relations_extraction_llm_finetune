"""Extraction schemas: main entity type + typed slots with definitions, localized labels and aliases."""
from __future__ import annotations

import random
from dataclasses import dataclass, field

from . import lexicon as L


@dataclass
class Slot:
    name: str
    type: str  # id|date|location|org|status|person|amount|text
    definition: str
    gen: str  # lexicon generator key or "date"/"status"
    aliases: list[str] = field(default_factory=list)
    labels: dict = field(default_factory=dict)


@dataclass
class Schema:
    id: str
    main_type: str
    main_definition: str
    slots: list[Slot]
    container_slot: str  # slot holding the containing org (H6)
    id_slot: str | None = None
    instructions: list[str] = field(default_factory=list)  # schema-specific rules; "{slot}" = slot name (rename-safe)

    def slot(self, name: str) -> Slot:
        return next(s for s in self.slots if s.name == name)

    def to_prompt_dict(self, rename: dict | None = None, drop_defs: bool = False) -> dict:
        rename = rename or {}
        names = {s.name: rename.get(s.name, s.name) for s in self.slots}
        return {
            "main_entity": {"type": self.main_type, **({} if drop_defs else {"definition": self.main_definition})},
            "slots": [{"name": rename.get(s.name, s.name), "type": s.type,
                       **({} if drop_defs else {"definition": s.definition})} for s in self.slots],
            **({"instructions": [x.format(**names) for x in self.instructions]}
               if self.instructions and not drop_defs else {}),
        }


def _vehicle_main(rng, lang):
    v, c = rng.choice(L.VEHICLES[lang]), rng.choice(L.COLORS[lang])
    return {"he": f"{v} {c}", "fa": f"{v} {c}", "en": f"{c} {v}"}[lang] if rng.random() < 0.7 else v


MAIN_GEN = {
    "vehicle": _vehicle_main,
    "shipment": L.shipment_main,
    "person_employment": L.person,
    "asset": L.asset_main,
    "meeting": L.meeting_main,
    "contract": L.contract_main,
    "account": L.account_main,
    "vessel": L.vessel_main,
}

SCHEMAS: dict[str, Schema] = {s.id: s for s in [
    Schema("vehicle", "vehicle", "A specific vehicle (make/model, optionally color) mentioned in the document.", [
        Slot("plate", "id", "License plate number of the vehicle.", "plate", ["license_plate", "registration"]),
        Slot("location", "location", "Where the vehicle currently is / is parked (not where it was made or previously was).",
             "location", ["current_location", "parked_at"]),
        Slot("date", "date", "The date of the main upcoming/current event for the vehicle (pick-up, arrival, release). "
             "Not manufacture dates or dates of earlier messages.", "date", ["event_date", "pickup_date"]),
        Slot("status", "status", "Latest status of the vehicle.", "status", ["current_status", "state"]),
        Slot("owner_org", "org", "Organization that owns / operates the vehicle (not the manufacturer or insurer).",
             "org", ["owner", "fleet_owner"]),
    ], "owner_org", "plate"),
    Schema("shipment", "shipment", "A shipment / consignment of goods.", [
        Slot("tracking_id", "id", "Tracking number of the shipment.", "tracking_id", ["tracking_number", "awb"]),
        Slot("origin", "location", "Where the shipment was sent from.", "location", ["from"]),
        Slot("destination", "location", "Where the shipment is going to.", "location", ["to", "dest"]),
        Slot("date", "date", "Expected or actual delivery date.", "date", ["delivery_date", "eta"]),
        Slot("status", "status", "Latest status of the shipment.", "status", ["state"]),
        Slot("carrier_org", "org", "Carrier/logistics company handling the shipment.", "org", ["carrier"]),
    ], "carrier_org", "tracking_id"),
    Schema("person_employment", "person", "A person and their current employment.", [
        Slot("id_number", "id", "Personal / employee identification number.", "national_id", ["person_id", "employee_id"]),
        Slot("role", "text", "Current job title / role.", "role", ["job_title", "position"]),
        Slot("employer_org", "org", "Current employer (not former employers).", "org", ["employer", "company"]),
        Slot("location", "location", "Where the person currently works.", "location", ["work_location"]),
        Slot("start_date", "date", "Start date of the current job (not birth date, not previous jobs).", "date",
             ["employment_start", "hired_on"]),
    ], "employer_org", "id_number"),
    Schema("asset", "asset", "An equipment item / asset.", [
        Slot("serial", "id", "Serial number of the asset.", "serial", ["serial_number", "sn"]),
        Slot("assigned_to", "person", "Person currently holding the asset.", "person", ["holder", "custodian"]),
        Slot("location", "location", "Current location of the asset.", "location", ["site"]),
        Slot("date", "date", "Date of current assignment / return.", "date", ["assignment_date"]),
        Slot("status", "status", "Latest status of the asset.", "status", ["state"]),
        Slot("owner_org", "org", "Organization that owns the asset.", "org", ["owner"]),
    ], "owner_org", "serial"),
    Schema("meeting", "event", "A meeting / event.", [
        Slot("date", "date", "The date the event takes place (latest scheduled date).", "date", ["event_date", "when"]),
        Slot("location", "location", "Where the event takes place.", "location", ["venue", "where"]),
        Slot("organizer_org", "org", "Organization that organizes the event.", "org", ["organizer", "host"]),
        Slot("status", "status", "Latest status of the event.", "status", ["state"]),
    ], "organizer_org", None),
    Schema("contract", "contract", "A contract / agreement.", [
        Slot("contract_id", "id", "Contract number.", "contract_id", ["agreement_no", "ref"]),
        Slot("supplier_org", "org", "Supplier organization.", "org", ["supplier", "vendor"]),
        Slot("client_org", "org", "Client organization.", "org", ["client", "buyer"]),
        Slot("date", "date", "Signing / effective date.", "date", ["signed_on", "effective_date"]),
        Slot("value", "amount", "Monetary value of the contract.", "amount", ["amount", "price"]),
        Slot("status", "status", "Latest status of the contract.", "status", ["state"]),
    ], "client_org", "contract_id"),
    Schema("account", "bank_account", "A bank account.", [
        Slot("account_number", "id", "Bank account number.", "account_number", ["acct_no", "iban"]),
        Slot("holder", "person", "Account holder.", "person", ["owner_name"]),
        Slot("bank_org", "org", "The bank where the account is held.", "bank", ["bank"]),
        Slot("branch_location", "location", "Branch location.", "location", ["branch"]),
        Slot("date", "date", "Date of the latest account action (opening/freeze/closing).", "date", ["action_date"]),
        Slot("status", "status", "Latest account status.", "status", ["state"]),
    ], "bank_org", "account_number"),
    Schema("vessel", "vessel", "A ship / vessel.", [
        Slot("imo", "id", "IMO number of the vessel.", "imo", ["imo_number", "ship_id"]),
        Slot("port", "location", "Port where the vessel currently is or is heading to.", "location", ["current_port"]),
        Slot("date", "date", "Arrival / departure date of the current voyage.", "date", ["eta", "voyage_date"]),
        Slot("status", "status", "Latest status of the vessel.", "status", ["state"]),
        Slot("operator_org", "org", "Operator / owner company of the vessel.", "org", ["operator", "owner"]),
    ], "operator_org", "imo"),
]}


_LOC_RULES = [
    "Locations: {loc_was} = the base before the latest move, {loc_now} = the current base, {loc_future} = a CONFIRMED "
    "next base. Read the whole thread: a later message / correction supersedes earlier ones (yesterday's 'now' becomes "
    "{loc_was} after a confirmed move). Rejected, proposed, 'if approved' or cancelled places are null, and so are "
    "meeting venues, transit / stop-over cities, birthplaces, billing / postal addresses and the sender's signature city.",
    "Copy the place exactly as written at the fact (city, district, building or site name); never output two places in "
    "one value.",
    "Long documents: one entity's facts may be 20+ lines apart, in either order (a roster, heading or single prose mention "
    "far before or after the facts, which use the name only). Link them by the name. A heading, mid-document sub-title, "
    "report title, letterhead or metadata line ('Report from <org>:', '-- <org> / Bushehr site --', 'Location: <place>', "
    "'Division: <unit>', 'Owner: <org>') applies to every item under it until the next heading / block.",
    "Identifiers: {id} is the entity's own number only. Message-IDs, ticket / invoice / PO numbers of other things, "
    "phone numbers, postal / zip codes, national-card numbers and another entity's number written in the same sentence "
    "are NOT {id}. Example: 'Ali Navabi (staff no. EM-4471, postal code 14155-6619)' -> {id} = 'EM-4471'.",
    "Real, well-known public figures quoted in reading lists or press clips are not records.",
]

# Relation-style schemas for the long INSS-hard-v3 documents (LLM-written; no lexicon generators).
# Kept out of SCHEMAS so the synthetic generators that sample SCHEMAS are unaffected; schema_of() resolves both.
INSS_V3_SCHEMAS: dict[str, Schema] = {s.id: s for s in [
    Schema("person_affiliation", "person", "A person named in the document and their employment and locations.", [
        Slot("id_number", "id", "The person's own personal / employee / staff identification number (not message, "
             "ticket, invoice, phone or passport-of-another-person numbers).", "", ["employee_id", "staff_no"]),
        Slot("role", "text", "The person's current job title / role.", "", ["job_title", "position"]),
        Slot("employed_by_org", "org", "Non-state organization (company, NGO, think tank, media outlet, private "
             "university) that currently employs the person. Null if the person is employed by a state body.",
             "", ["employer_org"]),
        Slot("employed_by_state", "org", "State / government body (ministry, municipality, state agency, public "
             "university) that currently directly employs the person. Null if employed by a non-state organization; "
             "a consulting, advisory or liaison relationship alone does not count.", "", ["state_employer"]),
        Slot("loc_was", "location", "Place where the person was previously based (before the latest move).", "",
             ["previous_location"]),
        Slot("loc_now", "location", "Place where the person is currently based.", "", ["current_location"]),
        Slot("loc_future", "location", "Place where the person is confirmed to be going to be based in the future "
             "(not a rejected or merely hypothetical option).", "", ["future_location"]),
    ], "employed_by_org", "id_number", [x.replace("{id}", "{id_number}") for x in _LOC_RULES] + [
        "One record per named person whose employment or base is described (not people only mentioned as senders, "
        "authors or quoted public figures). main_entity = the person's name as written at their facts.",
        "Exactly one of {employed_by_org} / {employed_by_state} is normally non-null: a ministry, municipality, governorate, "
        "state company / agency or public university goes to {employed_by_state}; a company, NGO, think tank, media "
        "outlet or private university goes to {employed_by_org}. Secondment, consulting, advisory, liaison or a "
        "former employer does NOT count; a sponsor, host or e-mail domain is not an employer.",
        "{role} is the current job title as written for that person (often only in a roster or signature far from the "
        "other facts); not the title of a former job or of another person.",
        "Example: 'Staff of Mapna Group - Kish office' (heading) ... 30 lines later: 'Sara Rahimi, now on loan to the "
        "Ministry of Energy as advisor, moved from Bandar Abbas to Kish' -> {employed_by_org}='Mapna Group', "
        "{employed_by_state}=null, {loc_was}='Bandar Abbas', {loc_now}='Kish'.",
    ]),
    Schema("supply_relation", "supply_deal", "A supply deal: a specific item / service / consignment being supplied.", [
        Slot("ref_id", "id", "The deal's own reference / order / contract number (not message, ticket, invoice "
             "or phone numbers).", "", ["order_no", "reference"]),
        Slot("supplier_org", "org", "Organization that currently supplies the item or service (not a former, "
             "rejected or merely proposed supplier, nor a subcontractor or carrier).", "", ["supplier", "vendor"]),
        Slot("buyer_org", "org", "Organization that receives / pays for the item or service.", "", ["buyer", "client"]),
        Slot("loc_was", "location", "Place where the item was previously located / delivered before the latest change.",
             "", ["previous_location"]),
        Slot("loc_now", "location", "Place where the item is currently located / is currently delivered.", "",
             ["current_location"]),
        Slot("loc_future", "location", "Place where the item is confirmed to be delivered / moved in the future "
             "(not rejected or hypothetical).", "", ["future_location"]),
    ], "buyer_org", "ref_id", [x.replace("{id}", "{ref_id}") for x in _LOC_RULES] + [
        "One record per supply deal (a specific item / service / consignment); main_entity = the item / consignment name "
        "as written (e.g. '40 Saipa Shahin cars', 'MRI consumables, lot 3').",
        "{supplier_org} = the organization that CURRENTLY supplies it. A replaced supplier, a rejected or merely proposed "
        "bidder, a subcontractor, manufacturer, carrier / forwarder or broker is not the supplier. {buyer_org} = the "
        "organization that receives / pays, not the end-user department of another org or the consignee warehouse.",
        "A supplier / buyer named only in a section heading or letterhead above a list of orders applies to those orders.",
        "Locations describe where the ITEM was / is / will be delivered or stationed, not where the companies are based.",
    ]),
    Schema("asset_custody", "asset", "A specific physical asset named in the document (vehicle, building / office / "
           "warehouse, generator, machine, vessel, container) and who owns / operates it and where it is.", [
        Slot("asset_id", "id", "The asset's own identifier: licence plate, VIN / chassis no., land-registry / building "
             "no., serial or hull no. (not message, ticket, invoice, phone or postal-code numbers).", "",
             ["plate", "registry_no", "serial_no"]),
        Slot("owner_org", "org", "Non-state organization (company, NGO, cooperative, private university) that currently "
             "owns the asset. Null if the owner is a state body.", "", ["owner"]),
        Slot("owner_state", "org", "State / government body (ministry, municipality, state company / agency, public "
             "university) that currently owns the asset. Null if the owner is non-state.", "", ["state_owner"]),
        Slot("operator_org", "org", "Organization (state or non-state) that currently operates / uses / holds custody "
             "of the asset, when stated (lessee, contractor, user unit); may equal the owner.", "", ["operator", "lessee"]),
        Slot("loc_was", "location", "Place where the asset was previously located / based before the latest move.", "",
             ["previous_location"]),
        Slot("loc_now", "location", "Place where the asset is currently located / based.", "", ["current_location"]),
        Slot("loc_future", "location", "Place where the asset is confirmed to be moved / based in the future "
             "(not rejected or hypothetical).", "", ["future_location"]),
    ], "owner_org", "asset_id", [x.replace("{id}", "{asset_id}") for x in _LOC_RULES] + [
        "One record per specific physical asset (a vehicle, building / office / warehouse, generator, machine, vessel, "
        "container); main_entity = its name as written (e.g. 'white Toyota Hilux', 'Block C guest-house', "
        "'500 kVA generator #2'). Not asset classes or whole fleets.",
        "Owner: exactly one of {owner_org} (non-state) / {owner_state} (ministry, municipality, state company / agency, "
        "public university) is normally non-null. {operator_org} = who currently uses / operates / leases / holds custody "
        "(may be state or non-state, may equal the owner). A former owner, seller, broker, insurer, maintenance / repair "
        "contractor, manufacturer or the driver's employer when not stated as operator are none of these.",
        "An owner named only in a heading ('Vehicles registered to Tehran Municipality:') applies to every asset listed "
        "under it, even if the asset's move is reported many lines later.",
        "Example: 'Fleet of Tehran Municipality' (heading) ... later: 'the white Hilux (plate 22-ب-458-11) leased to Kayson "
        "Co. moved from Karaj to Qom' -> {asset_id}='22-ب-458-11', {owner_state}='Tehran Municipality', {owner_org}=null, "
        "{operator_org}='Kayson Co.', {loc_was}='Karaj', {loc_now}='Qom'.",
    ]),
]}


def gen_value(schema: Schema, slot: Slot, rng: random.Random, lang: str) -> dict:
    """Return {'value': surface, 'iso': iso-date|None}."""
    if slot.gen == "date":
        d = L.random_date(rng)
        s, style = L.format_date(d, lang, rng)
        return {"value": s, "iso": None if style == "hebcal" else d.isoformat(), "style": style}
    if slot.gen == "status":
        return {"value": rng.choice(L.STATUSES[schema.id if schema.id in L.STATUSES else "asset"][lang])}
    return {"value": L.GENERATORS[slot.gen](rng, lang)}


def gen_main(schema: Schema, rng: random.Random, lang: str) -> str:
    return MAIN_GEN[schema.id](rng, lang)


def schema_from_dict(sid: str, d: dict) -> Schema:
    """Inline schema (e.g. converted public data): {"main_type", "main_definition", "slots": [{name,type,definition}]}."""
    slots = [Slot(s["name"], s.get("type", "text"), s.get("definition", ""), "", s.get("aliases", []))
             for s in d["slots"]]
    return Schema(sid, d.get("main_type", "entity"), d.get("main_definition", ""), slots,
                  d.get("container_slot", ""), d.get("id_slot"))


def schema_of(sample: dict) -> Schema:
    if sample.get("schema"):
        return schema_from_dict(sample["schema_id"], sample["schema"])
    return INSS_V3_SCHEMAS.get(sample["schema_id"]) or SCHEMAS[sample["schema_id"]]
