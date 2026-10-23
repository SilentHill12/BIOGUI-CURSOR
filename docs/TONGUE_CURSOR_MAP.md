# Tongue ↔ cursor map

**Status:** proposed on 2026-10-02. The first tracking session's calibration blocks test it; there is no separate session of held postures. The landmarks are reference points on a continuous scale, not classes: the target moves smoothly, and each EMG bin is labelled with continuous (x, y).

## Frame
The cursor's 2D space is the inside of the mouth (the teeth, palate and floor), unrolled flat:
- **x = position along the arch.** From the left last molar (−1), through the front teeth (0), to the right last molar (+1). x measures distance along the arch, not straight left/right distance.
- **y = height, as five rows.** Each row runs left to right like the arch, so x means the same thing on every row.

| y | Row | At x = 0 (front) | At x = ±1 (sides) |
|---|---|---|---|
| +1 | **palate**: tip curled back onto the palate | middle of the palate | the palate's side wall beside the last upper molar, as high as the tip reaches |
| +0.5 | **upper gum line** | ridge just behind the upper front teeth | gum line of the last upper molar |
| 0 | **seam**: where the tip, moving up, crosses from the lower teeth onto the upper teeth | edge of the lower front teeth (overbite) or the upper front teeth (underbite) | where the molars meet |
| −0.5 | **lower gum line** | just behind the lower front teeth | gum line of the last lower molar |
| −1 | **floor**: tip dipped as low and as far back as it goes | floor of the mouth under the tongue | floor of the mouth beside the last lower molar |

The palate is narrower than the dental arch, so the palate row covers less distance from left to right. Its ends are still distinct points, so x keeps its meaning on that row too.

Throughout:
- the teeth just touch, without clenching (clenching adds jaw-muscle activity);
- the lips are closed and the jaw stays still;
- the tip stays in light contact with the teeth, palate or floor.

```
              x:  −1         −0.5         0          +0.5         +1
                  L last     L first      front      R first      R last
                  molar      premolar     teeth      premolar     molar
y = +1    palate          ·          ·          ·          ·          ·
y = +0.5  upper gum line  ·          ·          ·          ·          ·
y =  0    seam            ·          ·          ●          ·          ·
y = −0.5  lower gum line  ·          ·          ·          ·          ·
y = −1    floor           ·          ·          ·          ·          ·
```
- **Centre (0, 0):** the tip on the seam at the front teeth.
- **Diagonals:** the corner points. For example, (−1, +1) is the palate's side wall beside the left last upper molar.
- **In between:** positions between landmarks map to values in between.

## Different bites and teeth
Each person finds every landmark by touch in their own mouth, and the decoder is fit per person. So none of these change what the map means; they only shift where that person's points physically sit:
- overbite or underbite;
- a narrow or wide arch, or a high or low palate;
- missing teeth (use the nearest tooth);
- a retainer wire behind the front teeth.

The coordinates are relative, from floor to palate and from last molar to last molar, so they stay comparable across people.

## Position mode
- The cursor shows where the tip is on the map.
- The screen edges match the map edges: left/right are the last molars, top is the palate, bottom is the floor.
- To hold the cursor somewhere, hold the tip there.
- The two y extremes are full-range curls and dips, so holding them takes effort. A smooth target that only passes through the extremes briefly keeps this manageable.

## Velocity mode
- The map sets the cursor's velocity instead of its position.
- Tip at centre, or tongue relaxed: the cursor stays still.
- Tip moved toward a landmark: the cursor moves in that direction. Speed is proportional to the distance from centre, so the last molar, the palate or the floor means full speed.
- To stop, return to centre or relax.

## Diagonals
- The Kalman filter models each EMG feature as a weighted sum of x and y. It therefore assumes that a diagonal's EMG pattern ≈ the x pattern + the y pattern.
- The 2D calibration blocks let the fit see real diagonals.
- Test: fit on the 1D x and 1D y blocks only, then predict the 2D block.

## Expected EMG signature (to be confirmed by the first session)
- **x:** left/right asymmetry, because one side's muscles work harder. This is already visible in the silent-speech data.
- **y up:** styloglossus and palatoglossus lift and pull the back of the tongue, and the floor-of-mouth muscles (mylohyoid, geniohyoid) help lift it. The tip curl itself comes from muscles inside the tongue, which surface electrodes see poorly. Curling back is already visible in the silent-speech data.
- **y down:** genioglossus and hyoglossus pull the tongue down and back. They are deeper, so the surface signal may be weaker.
- **Risk:** both y extremes pull the tongue back, so they share retraction muscles. The decoder has to separate up from down using the muscles that differ between them. If up and down raise the same channels, the decoder can tell the distance from centre but not the direction.
- **Uneven x:** along the front teeth the movement is mostly sideways, and along the molars it is mostly front/back. So the EMG change per unit of x may differ between the front and the sides.

## Fallback map
Use this if the first session shows that y can't tell up from down:
- x = sideways shift of the whole tongue, not a trace along the arch;
- y = curl back (up) / extend (down).

x moves off the arch here because the arch already ties x to front/back movement. As a result, "curled back" and "far along the arch" would be nearly the same posture.
