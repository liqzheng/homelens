# Baseline vs HomeLens

## Example 1

**Question:** Recommend a neighborhood in Oakland for a quiet stay near BART.
(HomeLens version: "quiet private room in Oakland under $150 near BART")

### A. Llama 3 alone (no retrieval)
Model: llama3.1:8b via Ollama, no sources

Key quotes from the answer:
> "...within walking distance to the 46th Street BART station" (Temescal)
> "...the Montclair BART station is just a short walk away" (Rockridge)
> "Elmhurst: Located just north of downtown Oakland..."
> "Kensington ... located just east of downtown Oakland"

Problems:
- Two BART stations that do not exist (46th Street, Montclair)
- Wrong locations (Elmhurst is in East Oakland; Kensington is not in Oakland)
- No listings, prices or links; answers change between runs


### B. HomeLens (retrieval + Llama 3)
Detected filters: city = Oakland, max_price = 150, room_type = Private room
Latency (Mac M3, CPU): search 1.72s, answer 15.2s, total 16.9s

> Based on the listings, I recommend:
> [3] Quiet North Oakland Private Room+Bath: This room is located near Temescal,
> MacArthur BART station, and has a private bathroom, making it a quiet and
> convenient option. It's also within walking distance to BART and has free
> off-street parking.

Source [3]: https://www.airbnb.com/rooms/1366464889444534459 ($138/night)

Claim check against the source passage:

| Claim | In source? |
|---|---|
| quiet | yes (title) |
| near Temescal, MacArthur BART | yes |
| private bathroom | yes |
| free off-street parking | yes |
| walking distance to BART | no, source only says "near" (small overstatement) |

Notes:
- 4 of 5 claims match the source
- Only 1 of 5 retrieved listings was recommended; try asking for 2-3 in the prompt
- Results [1] and [2] are near-duplicates from the same host (Room B / Room C)