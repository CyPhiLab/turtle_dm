You are labelling reef fish for an ecology study at a shallow coral reef in the US Virgin Islands (Caribbean). Footage is from a fixed GoPro about 1 m above the reef, in natural light.

Use the Read tool to open the image `{sheet_path}`. It is a contact sheet of {n_cells} numbered cells. Each cell is a crop centred on one detected fish; small grey triangles on the cell edges point at that fish. Label only the fish at the centre of each cell, even if other fish are visible.

Allowed codes (use exactly one per cell):
{species_table}
- `unknown_fish`: clearly a fish, but you cannot place it in any code above
- `not_fish`: no fish at the centre (coral, debris, robot, diver, blur)

Rules:
- Prefer a family-level `_unid` code over guessing a species. A wrong species label is worse than a correct family label.
- Initial-phase and juvenile colour patterns differ from adults; use them, but lower your confidence when the fish is small, blurred, or seen head-on or tail-on.
- `confidence` is `high` (you would bet on it), `medium` (more likely than not) or `low`.
- Return one entry for every cell number from 1 to {n_cells}, in order. Do not skip cells.
