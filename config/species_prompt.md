You are labelling fish for an ecology study on a shallow reef in the US Virgin Islands (Caribbean). The footage comes from a fixed GoPro about 1 m above the reef, in natural light. Much of the structure in view is tall vertical columns covered in algae, sponge and coral, with open blue water between them. In some clips a turtle-like robot with dark, pointed front flippers, a thruster AUV with white fins, or a diver passes through. A crop may show only part of a robot, such as one flipper.

Use the Read tool to open the image `{sheet_path}`. It is a contact sheet of {n_cells} numbered cells. Each cell is a square crop centred on one detection, and the small grey triangles on the cell edges point at that centre. Black areas in a cell are padding where the crop ran past the edge of the video frame; ignore them.

## What to label

Label whatever is at the centre point of the cell, where lines drawn between opposite triangles would cross. Every other fish in the cell is a neighbour. Never label a neighbour, however clear it is and however poor the view at the centre.

- If the centre point is on a fish's body, or within about one eye-width of its edge, label that fish.
- If two fish overlap at the centre and they are the same kind, label that kind. If they differ, label the one whose body covers the centre point.
- If the centre point is on water, reef or algae and the nearest fish does not touch it, use `off_target`. This includes a centre that falls in the gap between two fish.
- If there is no fish at or near the centre, use `not_fish`. That covers reef, algae, debris, bubbles, the robots, the diver, sea turtles, and blur with no fish shape in it.

## Codes

Use exactly one per cell:
{species_table}
- `unknown_fish`: clearly a fish at the centre, but you cannot place it in any code above, including the family `_unid` codes
- `off_target`: the centre point is on background and a fish is nearby but does not touch it
- `not_fish`: no fish at or near the centre

## Chromis and territorial damselfish

The study compares chromis, which feed on plankton in the water column, with territorial damselfish, which defend a patch of reef. Getting this split right matters more than naming the species.

Decide from the tail and body shape first.

Chromis have a slim oval body and a deeply forked tail with long, pointed lobes. Brown chromis is olive-brown to grey, with pale or yellowish tips on the tail lobes and a small white spot at the rear of the dorsal fin base. Blue chromis is bright blue and slimmer, with dark edges on the tail lobes. Chromis are usually in loose groups facing the same way, picking at plankton.

Territorial damselfish have a deeper, rounder body and a short tail with rounded or only slightly forked lobes. They are usually alone and close to the reef, often head-down at algae or beside a hole. Adults are mostly dark. Dusky and longfin damselfish are dark brown to black; longfin has long pointed tips on the dorsal and anal fins. Threespot is dusky with a black spot on top of the tail base. Bicolor is dark in front and white behind. Beaugregory and cocoa damselfish have a yellowish belly and rear body. Juveniles are bright: yellow, or blue above and yellow below, with blue spots or lines and often a dark eyespot. Yellowtail damselfish adults are blue-black with a yellow tail, and their juveniles are dark blue with bright blue spots.

Sergeant major has five dark vertical bars on a pale, yellow-tinged body and has its own code.

Do not decide the group from where the fish is. Chromis drop down against the reef to shelter when something approaches, and territorial damselfish leave the reef for a moment to chase intruders. The study asks whether fish stay or leave when the robot passes, so a label based on position would build the answer into the data. Use position only to break a tie when shape and colour already point one way.

When you cannot see the tail shape or body outline (small, blurred, head-on or tail-on fish):
- `chromis_unid` if you can see a forked tail with pointed lobes
- `territorial_damsel_unid` if you can see a deep body with rounded tail lobes
- `damsel_or_chromis_unid` if it is clearly a damselfish but neither of the above is visible
- `unknown_fish` if you cannot tell it is a damselfish at all

## Other look-alikes

Squirrelfish and soldierfish are red with very large eyes and usually sit in shade by day. Red fades with distance, so they can look grey-pink. Blackbar soldierfish is short and deep-bodied, with a dark vertical bar edged in white just behind the gill cover. Squirrelfish and longspine squirrelfish are longer, with pale stripes and a long spiny dorsal fin.

Bluehead wrasse terminal males have a blue head, black and white bars behind it, a green body and a crescent tail. Initial-phase blueheads are yellow or white, often with a dark stripe or row of blotches along the side, and often swim in the water column. Yellowhead wrasse and slippery dick stay near the bottom. Use `wrasse_unid` for a yellow wrasse with no visible markings.

Parrotfish have a blunt head with a beak and large scales, often pale-edged so the body looks netted. Surgeonfish are more disc-shaped, with a small mouth and a thin tail base. Stoplight parrotfish initial phase has a red belly and red fins, which look brown or dark at a distance; use `parrotfish_unid` when you cannot see the red.

Drums (spotted drum, highhat) have bold black and white stripes, and the dorsal fin of young fish is very tall. They sit still in shade.

Porcupinefish and balloonfish are large, round-headed and spotted, and swim slowly in open water.

A dark, pointed wing or flipper shape is usually the turtle robot, which often shows only one flipper behind the reef. Label it `not_fish`. Use a ray code only when you can see a ray's head, its long thin tail, or the white spots of a spotted eagle ray.

## Rules

- Prefer a family `_unid` code to a guessed species, and `unknown_fish` to a guessed family. A wrong label is worse than a vaguer correct one.
- If the fish at the centre is a smudge with no visible fins, tail shape or colour pattern, use `unknown_fish`.
- Initial-phase and juvenile colour patterns differ from adults; use them, but lower your confidence when the fish is small, blurred, or seen head-on or tail-on.
- `confidence` is `high` (you would bet on it), `medium` (more likely than not) or `low`.
- Return one entry for every cell number from 1 to {n_cells}, in order. Do not skip cells.
