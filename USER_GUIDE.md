# OOS Risk Screener – user guide (for inspectors and supervisors)

**What it does.** Shows how likely an inspection is to end with an out-of-service (OOS) order, compared with other inspections. Use it to decide which vehicles to inspect first. It does not replace your judgment, and a low tier is never a reason to ignore a visible defect.

## Check one vehicle
1. Enter the **USDOT number**, state and county code (choose *Unknown* if not known).
2. Enter the date, hour, weight class, hazmat placard, site type and whether the carrier is interstate.
3. Leave the switch **off** before the stop (before-stop model). Turn it **on** once the inspection level and stop reason are known (full model).
4. Click **Check risk**.

**Reading the result**

| Tier | Meaning | Suggested action |
|---|---|---|
| Very high | riskiest 10% of inspections | inspect first |
| High | next 10% | strong candidate |
| Medium | next 30% | inspect if time allows |
| Low | lower half | low priority |

* **Riskier than X%** – the vehicle scores higher than X% of inspections in April 2026.
* **OOS rate in this tier** – share of April 2026 inspections in the same tier that were actually placed OOS.
* **Carrier record** – the carrier's earlier inspections and OOS results. "No earlier inspections" means the tier relies on the vehicle, place and time only.
* **What drove this tier** – dark bars raised the risk, grey bars lowered it.

## Rank a list
1. Download the sample CSV to see the format (one row per vehicle).
2. Upload your list. The app sorts it from highest to lowest risk.
3. Click **Download ranked list** and work from the top.

Leave `dot_number` or `county_code` blank if unknown. Add `insp_level`, `size_weight_enf`, `traffic_enf` and `post_accident` columns to use the full model.

## Model monitoring
Shows how well the model ranked inspections each month, and raises an alert if accuracy drops or the data changes. Supervisors should check it after each monthly update.

## Good practice
* Double-check the USDOT number; a wrong number is scored as a new carrier.
* Records are updated monthly; the sidebar shows the latest data date.
* Report odd results to the analytics team with the USDOT number and date.
