# Seeing Underground With Sound — Speaker Transcript

A plain-language script to read over `SeismicVideoPresentation` (seismic_presentation.py).
Written for people who know nothing about waves or geology.

How to use it:
- **[On screen]** tells you what the video shows at that point.
- The normal text is what you say. Speak slowly and stop at each `( pause )`.
- If you fall behind the video, skip the lines in *italics*. They are optional.

---

## Part 1 — What Is a Wave? (Wave Equation Opening)

**[On screen: one ball hanging on a spring, moving up and down, with a graph next to it]**

Let's start with something simple: a ball on a spring.
If I pull the ball down and let go, it bounces up and down.

**[On screen: "Resting Position" and "Amplitude A" labels]**

The place where the ball sits still is its **resting position**.
How far the ball moves away from that spot is called the **amplitude**.
Big amplitude means a big swing. Small amplitude means a small swing.
The graph just records that up-and-down movement over time. ( pause )

**[On screen: "2. Coupled 1D Mass-Spring Chain" — a row of balls joined by springs]**

Now let's connect lots of balls in a row with springs between them.
Push the first ball and it pushes on its neighbour, that one pushes the next, and so on.
No ball goes very far. Each one just wiggles around its own resting spot.
But the **push** travels all the way down the line.

That travelling push is a **wave**.
A wave moves energy from one place to another without carrying the material along with it. ( pause )

*It's like a stadium "Mexican wave": nobody leaves their seat, but the wave goes around the whole stadium.*

**[On screen: "3. Super fine chain" — the balls get smaller and closer together]**

Now imagine the balls getting smaller and smaller and closer and closer,
until it stops looking like a chain and looks like a smooth material, like air, water, or rock.

**[On screen: the wave equation and "We only Need this!"]**

What's left is one compact rule called the **wave equation**.
It tells us how a wave moves through any material.
The most important thing it tells us is the **speed** of the wave,
and that speed depends on two things: how **stiff** the material is, and how **heavy** it is.
Stiffer material means a faster wave. Heavier material means a slower wave.

This is the only formula you need for the rest of the talk, and I promise there won't be more maths. ( pause )

---

## Part 2 — Just for Fun: A Wave in 2D

**[On screen: "2D Wave Propagation on a Mass-Spring Grid" — a sheet of connected balls with ripples spreading out]**

Now let's turn that chain into a flat sheet, a whole grid of balls and springs.
Give it a kick in one spot and watch.

The wave spreads out in circles, just like when you drop a stone in a pond.
Every ball only moves up and down a little, but the ripple travels across the whole sheet. ( pause )

*Keep watching the edges. Where the ripple hits something, it bounces back.*

The bouncing is the key idea for the rest of the talk:
**when a wave hits something different, part of it comes back as an echo.** ( pause )

---

## Part 3 — Listening to the Earth: Marine Acquisition

**[On screen: "Marine Seismic Acquisition: Peering Into a Black Box" — a boat on the sea]**

Now let's use waves to do something useful.
We want to know what's under the sea floor: what kind of rock is down there, and where oil, gas, or water might be trapped.

The problem is that we can't see through solid rock. To us it's a **black box**.

**[On screen: the boat fires a sound pulse; wave goes down]**

So we use sound instead.
A boat tows a device that makes a short, loud "pop" of sound underwater.
That sound travels down into the earth as a wave, just like the ripples we just saw.

**[On screen: echoes bounce back up to the receivers R1 to R10]**

Each time the sound reaches a new rock layer, part of it bounces back up as an echo.
Behind the boat is a long line of underwater microphones, called **hydrophones**, and they listen for those echoes.

**[On screen: "Recorded Seismic Data (R1 – R10)" — wiggly lines]**

Each microphone records a wiggly line.
Wiggles that show up later came from deeper down, because the sound had further to travel.

**[On screen: "This recorded data is the ONLY thing we have!"]**

Remember this box of wiggles, because it's **our only clue**.
Everything we learn about the underground has to come from these recordings. ( pause )

---

## Part 4 — Two Ways to Read the Wiggles

**[On screen: the box of recorded wiggles]**

So we have these recordings. How do we turn wiggles into a picture of the underground?
There are two main ways.

**[On screen: Card 1 — Wave Equation approach, with a small moving wavefield]**

**The first way uses the wave equation.**
We use a computer to simulate the full sound wave travelling through the earth,
including every bounce, bend, and ripple,
and keep adjusting our guess of the earth until the simulated recordings match the real ones.
It's very powerful, but it's also very hard and takes a huge amount of computer power. ( pause )

**[On screen: Card 2 — No wave equation (Tomography), with orange arrival picks and straight ray lines]**

**The second way skips the full wave equation.**
We treat the sound like simple straight lines, or rays, and mostly ask one question:
*when did each echo arrive?*
From those arrival times we work out where the layers are and how fast sound moves through them.
This is called **tomography**, the same idea as a medical scan.

**[On screen: "SURPRISINGLY: MAIN WAY!"]**

Here's the surprise: the simpler second way is what the industry **mainly** uses.
It's fast and dependable, and when it's done carefully it gives very good pictures.
So that's the route we'll follow for the rest of this talk. ( pause )

---

## Part 5 — What Makes an Echo? Reflectivity

**[On screen: rock layers with density and speed; "Z = ρ · V"]**

Why does sound bounce back at some places and not others?

Every rock has a kind of "toughness" for sound.
Geophysicists call it **impedance**, but you can think of it as **how hard the rock is for sound to push through**.
It comes from two things: how heavy the rock is and how fast sound moves through it.

**[On screen: the reflectivity rule — same / harder / softer]**

The rule is simple:
- If sound goes from one rock into another rock with the **same** toughness, nothing bounces back.
- If it goes into a **harder** rock, it bounces back as a positive echo.
- If it goes into a **softer** rock, it bounces back as a negative, upside-down echo.

The bigger the change, the stronger the echo.

**[On screen: a staircase of rock toughness turning into spikes]**

If we mark every boundary with a spike showing how strong its echo is and which way it points,
we get a list of spikes down through the earth.
That list is called the **reflectivity**, or **reflectivity series**.
It's really the thing we want: a map of where the rock changes, and how. ( pause )

**[On screen: a pulse slides over the spikes and builds a wiggly trace]**

But our microphones don't record clean spikes.
The boat's "pop" isn't a perfect click. It's a short wobble of sound, which we call the **source pulse**.
Every spike gets "painted" with that wobble, and all the wobbles add together into the wiggly line we record.

**[On screen: "Recorded Trace = Missing #1 Reflectivity × Missing #2 Source Pulse"]**

So the recording mixes two things together, and **we don't know either of them**:
1. **The reflectivity**, which is the rock changes we're looking for.
2. **The source pulse**, which is the exact shape of the sound we sent down.

It's like hearing a song through a wall: you can't tell how much of what you hear is the singer and how much is the wall. ( pause )

**[On screen: a row of traces with one marked "WELL LOCATION" with a drilling rig — "ONE Location Gives Us Reflectivity!"]**

There is one place where we can cheat: **where a well has been drilled**.
At a well we can lower instruments straight down the hole and measure the rocks directly.
So at that one spot, we can work out the true reflectivity.

Next step: let's go down that well. ( pause )

---

## Part 6 — Reading the Rocks Down the Well: Well Logs

**[On screen: a tool lowered into a borehole; columns of curves appear: GR, Density, Sonic, Vp]**

When a well is drilled, a measuring tool is lowered on a cable down the hole.
As it moves, it records the rocks foot by foot. These recordings are called **well logs**.

Two of them matter most to us:
- **Density** tells us how heavy the rock is.
- **Sonic** tells us how fast sound travels through the rock.

*The other curve, gamma ray, helps tell shale from sand, and so it helps us name the layers.*

**[On screen: Impedance track "Z = ρb × Vp"]**

Multiply density by sound speed and we get the rock's **toughness for sound**, its impedance, at every depth.
You can see it jump at each layer boundary: soft shale, then a gas sand, then hard limestone, then shale again.

**[On screen: a scanner moves down and spikes appear in the "Reflectivity R(z)" track]**

Now we just scan down the well.
Wherever the toughness jumps, we draw a spike. Up for harder, down for softer, and taller for a bigger jump.

That's it. **That's the reflectivity series at the well, calculated from real measurements.**
We've filled in Missing Piece #1, at least at this one spot. ( pause )

---

## Part 7 — The Source Pulse, the Well Tie, and the Whole Survey

**[On screen: "same earth", three different pulses: sharp pop, low boom, ringing bubble]**

Why does the source pulse matter so much?
Here's the **same** set of rock layers hit with three different sounds:
a sharp pop, a low boom, and a ringing bubbly sound.

Look at the results: the same rocks give **three completely different recordings**.
If we don't know which sound we sent down, we can't read the recordings properly. ( pause )

**[On screen: "2. Deriving the Source Pulse at the Well (Well Tie)"]**

The well solves this.
At the well we now know the reflectivity, and we also have the real recording from the boat at that same spot.
Recording = reflectivity mixed with pulse. We know two of those three, so we can work out the third: **the source pulse**.

Lining up the well with the seismic recording like this is called a **well tie**.
Now we've found Missing Piece #2. ( pause )

**[On screen: "3. Purpose of De-blurring" / "3. How De-blurring Works"]**

Once we know the pulse, we can undo it.
Think of the pulse as a **blur** smeared over every spike.
Because we know exactly what the blur looks like, we can remove it and sharpen the recording back into clean spikes.
This is called **de-blurring**. *Geophysicists call it deconvolution.*

**[On screen: "4. Deriving the Reflectivity Series Across the Entire Seismic Survey"]**

And here's the big win.
The boat used the **same sound** across the whole survey,
so the pulse we found at one well works **everywhere**.
We de-blur every recording, and now we have the reflectivity, the map of rock changes, across the entire survey,
not only at the well. ( pause )

---

## Part 8 — Are We Happy Now? No: Noise

**[On screen: "Are we happy now?" — a clean section turns noisy]**

So are we happy now? We have reflectivity everywhere.

**No.** Real data isn't this clean.
The recordings are full of **noise**: waves from the sea, the boat engine, the weather, other ships, and many other unwanted sounds.
The echoes we care about are buried in that noise. ( pause )

**[On screen: rays from several angles all hitting the same underground line]**

How do we fight noise? We **photograph every spot more than once**.
As the boat moves along, each point underground gets hit by sound from many angles: nearly straight down, a bit wider, wider still.
Each angle is another "photo" of the same spot.

Real echoes from the rock show up in **every** photo. Noise is random, so it doesn't.
If we combine all the photos properly, the real signal adds up and the noise cancels out.
The next scene shows how. ( pause )

---

## Part 9 — Combining the Photos: NMO and Stacking

**[On screen: "1. How Seismic Surveys Work: Multi-Angle 'Photos' of Every Line"]**

Imagine slicing the underground into thin vertical lines.
Every line is photographed from many angles: Photo 1 nearly straight down, Photo 2 a bit wider, Photo 3 wider, Photo 4 wider still.

**[On screen: "Inside One CMP Line: Why Wider-Angle 'Photos' Curve"]**

Let's open one line and put all its photos side by side.
Even though the rock layers are flat, the echoes form a **curve**.
That's because the wide-angle sound travels a longer, slanted path, so it arrives later.

**[On screen: "2. Finding the Right Speed: Velocity Analysis" — trial speeds bending the curves]**

To combine the photos, we first have to **flatten** those curves.
How much to flatten depends on how fast sound travels through the rock.
So we try lots of speeds.
Too slow and the curve bends up. Too fast and it sags down. At the right speed, the echo lies perfectly flat.

**[On screen: alignment score with peaks]**

The computer scores each speed, and the peaks show the right speed for each layer.
Notice that deeper rocks are faster, because they're more squeezed together.

**[On screen: "3. Applying NMO Correction & The Stretch Mute"]**

Using those speeds, we flatten all the echoes. *This is called NMO correction.*
The very wide-angle shallow parts get stretched out of shape, so we simply cut those bits out.

**[On screen: stacking — traces added together, noise cancelling]**

Now all the photos line up, and we add them together. This is called **stacking**.
The real echoes get stronger and the random noise fades away.

**[On screen: the full stacked section]**

Do that for every line and we get a clean picture of the underground. ( pause )

---

## Part 10 — Are We Happy Now? No: Curved Rocks Lie

**[On screen: "Are we happy now?" — a hump and a bowl in the rock]**

So are we happy now? We have a clean picture.

**Not yet.** Rock layers aren't always flat.
Sometimes they bend up into a **hump**, which geologists call an *anticline*,
or sag down into a **bowl**, called a *syncline*.

**[On screen: the hump looks wider, the bowl looks pinched]**

On curved rock, the echoes don't come straight back up. They bounce off at an angle.
But our picture assumes every echo came from straight below the microphone.
So in the picture, **a hump looks bigger and wider than it really is, and a bowl looks smaller and pinched**.
Things appear in the wrong place.

**[On screen: arrows move the echoes back to their true positions — "This process is called MIGRATION!"]**

To fix this, we move every echo back to the spot where it **really** bounced.
This process is called **migration**. ( pause )

---

## Part 11 — Migration: Rewinding the Wave Movie

**[On screen: "1. Why NMO & Stacking Aren't Enough: Curved Rock Lies!"]**

Here's the true hump on the left, and on the right what our stacked picture shows.
The real bounces (solid lines) are angled, but we plotted them straight down (dashed lines).
The result is that the hump looks too wide and too shallow on its sides.

**[On screen: "2. How Real 2D Sound Waves Bounce Off the Anticline"]**

Let's watch a real sound wave.
It spreads down from the surface, hits the curved hump, and echoes back up to the microphones.
The top of the hump is closest, so its echo arrives first.

**[On screen: "3. How Migration Works: Rewinding the Wave Movie"]**

Now the clever part. On the computer, we play two movies:
1. The sound going **down** from the boat, played forwards.
2. The recorded echoes, played **backwards in time**, so they travel back down into the earth.

Wherever the two movies **meet** is where the echo really bounced.
The computer marks those meeting points, and the true shape of the rock appears.
*This method is called Reverse Time Migration.*

**[On screen: "4. The Payoff: Unmigrated Stack vs. Multi-Shot RTM"]**

We repeat this for many shots along the surface and add them up.
On the left is the old, distorted picture. On the right is the migrated picture, with the hump in its true shape and position.

**[On screen: a well drilled on the side of the hump — miss vs hit]**

Why does it matter? Drill using the wrong picture and you can **miss** the target completely.
Drill using the migrated picture and you **hit** it.
Drilling one well can cost tens of millions, so getting the picture right matters a lot. ( pause )

---

## Part 12 — Are We Happy Now? Yes!

**[On screen: "YES — The Seismic Survey Is Complete!" — final section with layers, a gas cap at the top of the hump, and a well]**

So are we happy now?

**Yes!**

Let's look back at the whole journey:
- We started with a ball on a spring and found the **wave equation**: the rule for how waves travel.
- We sent **sound** into the earth from a boat and recorded the **echoes**, our only clue.
- We learned that echoes come from **changes in rock**, which we call reflectivity.
- We used a **well** to measure the rocks directly and to find the **shape of our sound**.
- We **removed the blur** and got reflectivity across the whole survey.
- We **photographed every spot from many angles** and combined them to remove the noise.
- And we **moved every echo back to its true place** with migration.

The result is a clear, honest picture of the rocks far below the sea floor.
Here you can even see where gas is trapped at the top of the hump.
All of it came from sound, echoes, and that one simple rule we started with.

Thank you. ( pause, end )

---

### Simple glossary (for questions)

| Word | Plain meaning |
|---|---|
| Wave | A disturbance that travels and carries energy, not material |
| Amplitude | How big the swing is |
| Wave equation | The rule for how waves travel; it gives their speed |
| Hydrophone | Underwater microphone |
| Trace | One microphone's recording, a wiggly line |
| Impedance | How hard a rock is for sound to push through (heaviness × sound speed) |
| Reflectivity | How strongly, and which way, sound bounces at each rock change |
| Source pulse | The exact shape of the sound we sent down |
| Well log | Measurements taken by lowering a tool down a drilled hole |
| Well tie | Matching the well measurements to the seismic recording |
| De-blurring (deconvolution) | Removing the source pulse to get sharp spikes |
| Tomography | Working out the underground from echo arrival times, like a medical scan |
| NMO correction | Flattening the curved echoes so the photos line up |
| Stacking | Adding the photos together so signal grows and noise cancels |
| Anticline / Syncline | A hump / a bowl in the rock layers |
| Migration | Moving echoes back to where they really came from |
