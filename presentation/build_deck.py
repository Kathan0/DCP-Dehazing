"""Build the final presentation as an editable PowerPoint file.

    python presentation/build_deck.py          # writes presentation/DCP_Dehazing_Presentation.pptx

The PDF is exported from that file by PowerPoint (see presentation/README.md).
Run scripts/make_figures.py and scripts/make_demo.py first: the slides use their
figures and the E006 demo video. Positions and sizes are in pixels of a
1920 x 1080 slide (1 px = 0.5 pt), the same canvas as the online deck.
"""
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Emu, Pt

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "presentation" / "DCP_Dehazing_Presentation.pptx"

# Palette (the same as the figures and the online deck).
PAPER, CARD, NIGHT, NIGHT_CARD = "FCFCFB", "F0EEE8", "15202B", "213041"
INK, BODY, MUTED = "14181F", "3F4753", "5F6670"
BLUE, BLUE_BRIGHT, ORANGE, STATEMENT = "1F64B8", "2A78D6", "D35A26", "1F64B8"
ON_NIGHT, ON_NIGHT_BODY, ON_NIGHT_ACCENT, ON_BLUE_SOFT = "F4F2EC", "C5CED8", "7FB0EE", "D6E6FA"

HEAD_FONT, BODY_FONT = "Segoe UI Semibold", "Segoe UI"
LEFT, WIDTH = 128, 1664          # slide margins: content spans x = 128 .. 1792

FIG = {
    "cover": ROOT / "presentation/assets/cover_split.png",
    "maps": ROOT / "results/phase4/demo/refinement_maps.png",
    "tradeoff": ROOT / "results/phase2/figures/refinement_tradeoff.png",
    "ablation": ROOT / "results/phase2/figures/ablation_psnr.png",
    "variants": ROOT / "results/phase3/figures/fidelity_vs_stability.png",
    "byhaze": ROOT / "results/phase3/figures/flicker_by_transmission.png",
    "sky": ROOT / "presentation/assets/sky_failures.png",
    "floor": ROOT / "results/phase4/figures/floor_sweep.png",
    "demo_still": ROOT / "presentation/assets/demo_still.png",
    "demo_video": ROOT / "results/phase4/demo/E006_comparison.mp4",
}


# ----------------------------------------------------------------------------- drawing helpers

def px(value):
    """Pixels of the 1920-wide canvas to EMU (12192000 EMU = 13.333 in = 1920 px)."""
    return Emu(int(round(value * 6350)))


def background(slide, color):
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = RGBColor.from_string(color)


def text(slide, x, y, w, h, paragraphs, size=28, color=BODY, font=BODY_FONT,
         align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, spacing=1.15):
    """A text box. paragraphs: a string, or a list whose items are strings or
    lists of (text, italic) runs."""
    box = slide.shapes.add_textbox(px(x), px(y), px(w), px(h))
    frame = box.text_frame
    frame.word_wrap = True
    frame.vertical_anchor = anchor
    frame.margin_left = frame.margin_right = frame.margin_top = frame.margin_bottom = 0
    for i, para in enumerate([paragraphs] if isinstance(paragraphs, str) else paragraphs):
        p = frame.paragraphs[0] if i == 0 else frame.add_paragraph()
        p.alignment = align
        p.line_spacing = spacing
        for run_text, italic in ([(para, False)] if isinstance(para, str) else para):
            run = p.add_run()
            run.text = run_text
            run.font.size = Pt(size / 2)
            run.font.name = font
            run.font.italic = italic
            run.font.color.rgb = RGBColor.from_string(color)
    return box


def card(slide, x, y, w, h, color=CARD):
    shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, px(x), px(y), px(w), px(h))
    shape.adjustments[0] = min(16 / min(w, h), 0.5)   # 16 px corner radius
    shape.fill.solid()
    shape.fill.fore_color.rgb = RGBColor.from_string(color)
    shape.line.fill.background()
    shape.shadow.inherit = False
    return shape


def picture(slide, path, x, y, w, h):
    """Place an image inside the box (x, y, w, h), keeping its aspect ratio, centred."""
    img_w, img_h = Image.open(path).size
    scale = min(w / img_w, h / img_h)
    pw, ph = img_w * scale, img_h * scale
    return slide.shapes.add_picture(str(path), px(x + (w - pw) / 2), px(y + (h - ph) / 2), px(pw), px(ph))


def arrow(slide, x, y):
    shape = slide.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, px(x), px(y), px(40), px(28))
    shape.fill.solid()
    shape.fill.fore_color.rgb = RGBColor.from_string(BLUE_BRIGHT)
    shape.line.fill.background()
    shape.shadow.inherit = False


def heading(slide, eyebrow, title, dark=False):
    text(slide, LEFT, 128, WIDTH, 36, eyebrow, size=24, color=ON_NIGHT_ACCENT if dark else BLUE,
         font=HEAD_FONT)
    text(slide, LEFT, 176, WIDTH, 80, title, size=56, color=ON_NIGHT if dark else INK, font=HEAD_FONT)


def stat(slide, x, y, w, value, caption, value_color=INK, caption_color=MUTED, caption_h=40):
    """A big number with a caption under it."""
    text(slide, x, y, w, 120, value, size=104, color=value_color, font=HEAD_FONT, spacing=1.0)
    text(slide, x, y + 124, w, caption_h, caption, size=24, color=caption_color)


def page_number(slide, number, color=MUTED):
    text(slide, 1592, 1000, 200, 36, str(number), size=24, color=color, align=PP_ALIGN.RIGHT)


def notes(slide, words):
    slide.notes_slide.notes_text_frame.text = words


def new_slide(deck, color):
    slide = deck.slides.add_slide(deck.slide_layouts[6])   # blank layout
    background(slide, color)
    return slide


# ----------------------------------------------------------------------------- slides

def cover(deck):
    s = new_slide(deck, NIGHT)
    text(s, LEFT, 300, 760, 80, "CS7.404 DIGITAL IMAGE PROCESSING · FINAL PRESENTATION", size=24,
         color=ON_NIGHT_ACCENT, font=HEAD_FONT)
    text(s, LEFT, 400, 780, 210, ["Haze Removal via", "Dark Channel Prior"], size=88, color=ON_NIGHT,
         font=HEAD_FONT, spacing=1.0)
    text(s, LEFT, 640, 760, 100, "with a temporally consistent video extension", size=36,
         color=ON_NIGHT_BODY)
    text(s, LEFT, 790, 760, 40, "Sohail Memon · Kathan Patel · Md Taufique Hussain", size=24,
         color=ON_NIGHT_BODY)
    picture(s, FIG["cover"], 972, 222, 820, 616)
    text(s, 972, 854, 820, 40, "Left: hazy input. Right: our result (SOTS outdoor).", size=24,
         color=ON_NIGHT_BODY)
    notes(s, "We implemented the Dark Channel Prior method for removing haze from a single image, "
             "entirely from first principles and with no learned components. We then extended it to "
             "video, and studied its best-known failure. Three parts: single image, video, failure case.")


def problem(deck, n):
    s = new_slide(deck, PAPER)
    heading(s, "THE PROBLEM", "Haze mixes the scene with scattered airlight")
    text(s, LEFT, 316, WIDTH, 80, [[("I", True), ("(", False), ("x", True), (") = ", False), ("J", True),
                                    ("(", False), ("x", True), (") ", False), ("t", True), ("(", False),
                                    ("x", True), (") + ", False), ("A", True), (" (1 − ", False),
                                    ("t", True), ("(", False), ("x", True), ("))", False)]],
         size=56, color=INK, font=HEAD_FONT)
    for i, (title, body) in enumerate([("J — the scene", "The haze-free image we want back."),
                                       ("t — transmission", "How much scene light survives; falls with depth."),
                                       ("A — airlight", "The colour of the haze itself, one value per image.")]):
        x = LEFT + i * 576
        card(s, x, 440, 544, 210)
        text(s, x + 36, 476, 472, 50, title, size=36, color=INK, font=HEAD_FONT)
        text(s, x + 36, 540, 472, 90, body, size=28)
    text(s, LEFT, 700, WIDTH, 110, "Four unknowns per pixel, three observations. On video, a second "
                                   "problem: per-frame dehazing flickers.", size=36)
    page_number(s, n)
    notes(s, "The scattering model: what the camera sees is the scene, attenuated by the transmission, "
             "plus airlight. For each pixel we observe three colour values but need to recover the three "
             "colour values of J and the transmission, and A is unknown too. So the problem is "
             "under-constrained. Applied to video frame by frame, dehazing also flickers, which the "
             "original paper never addresses.")


def prior(deck, n):
    s = new_slide(deck, PAPER)
    heading(s, "THE METHOD", "In haze-free patches, some channel is almost black")
    text(s, LEFT, 300, WIDTH, 110, "He, Sun and Tang’s Dark Channel Prior turns that observation into an "
                                   "estimate of t. Five stages, each written from its equation:", size=36)
    steps = [("Dark channel", "min over colour, then over a 15×15 patch"),
             ("Airlight A", "brightest pixel among the top 0.1% of the dark channel"),
             ("Raw t", "1 − ω · dark(I / A), ω = 0.95"),
             ("Refine t", "soft matting, guided filter or fast guided filter"),
             ("Recover J", "(I − A) / max(t, t₀) + A, t₀ = 0.1")]
    step_w, gap = (WIDTH - 4 * 72) / 5, 72
    for i, (title, body) in enumerate(steps):
        x = LEFT + i * (step_w + gap)
        card(s, x, 470, step_w, 230)
        text(s, x + 28, 498, step_w - 56, 50, title, size=36, color=INK, font=HEAD_FONT)
        text(s, x + 28, 560, step_w - 56, 130, body, size=24, color=MUTED)
        if i < 4:
            arrow(s, x + step_w + 16, 571)
    page_number(s, n)
    notes(s, "The prior: in most local patches of a haze-free outdoor image, at least one colour channel "
             "has a very dark pixel. Haze adds airlight and lifts that minimum, so the dark channel of the "
             "hazy image measures how much haze there is. The pipeline has five stages. Refinement is "
             "needed because the raw transmission is constant within each patch and so looks blocky; we "
             "implemented three refiners and compare them.")


def built(deck, n):
    s = new_slide(deck, PAPER)
    heading(s, "IMPLEMENTATION", "Every stage from scratch, running on the GPU")
    cards = [("O(N)", "van Herk / Gil–Werman min filter for the dark channel: three comparisons per "
                      "pixel at any patch size."),
             ("CG", "Our own sparse matting Laplacian and Jacobi-preconditioned conjugate-gradient solver."),
             ("85", "Tests, run on CPU and GPU, including a synthetic round trip with known A and t.")]
    for i, (big, body) in enumerate(cards):
        x = LEFT + i * 566
        card(s, x, 300, 534, 340)
        text(s, x + 36, 336, 462, 120, big, size=104, color=BLUE, font=HEAD_FONT, spacing=1.0)
        text(s, x + 36, 470, 462, 150, body, size=28)
    text(s, LEFT, 690, WIDTH, 110, "PyTorch serves only as a GPU array library: no learned component and no "
                                   "training anywhere. OpenCV’s erosion and guided filter appear only in "
                                   "tests, as references.", size=36)
    page_number(s, n)
    notes(s, "The proposal required every stage of the method to be ours, with libraries only for "
             "infrastructure. The dark channel uses the van Herk / Gil-Werman sliding minimum, the guided "
             "filter uses our own integral-image box filter, and soft matting uses our own Laplacian "
             "assembly and conjugate-gradient solver. At the team's request everything runs on PyTorch "
             "tensors, so the same code runs on GPU or CPU, and a test checks the two agree. The round-trip "
             "test hazes a synthetic scene with a known A and t, and checks we recover A to one part in a "
             "million.")


def maps(deck, n):
    s = new_slide(deck, PAPER)
    heading(s, "REFINEMENT", "Refinement snaps transmission to edges")
    picture(s, FIG["maps"], LEFT, 296, WIDTH, 640)
    page_number(s, n)
    notes(s, "White means clear, black means dense haze. The raw transmission comes from a 15 by 15 minimum "
             "filter, so it is constant within blocks and bleeds across edges. Without refinement, the "
             "recovered image gets halos at every depth edge. All three refiners snap the map to the "
             "building outlines; the guided and fast guided results look the same as soft matting.")


def tradeoff(deck, n):
    s = new_slide(deck, PAPER)
    heading(s, "REFINEMENT · ALL 1,000 SOTS IMAGES", "Guided filter: same quality, 100× faster")
    picture(s, FIG["tradeoff"], LEFT, 296, WIDTH, 630)
    page_number(s, n)
    notes(s, "Each method is a pair of points: GPU in blue, CPU in orange; quality is identical on both. "
             "Refinement adds about 1.2 to 1.9 dB. The guided filter is marginally better than soft "
             "matting, by 0.15 to 0.19 dB, and 107 times faster on the GPU: 28 milliseconds against 3 "
             "seconds per image indoors. On the CPU the gap is about 250 times: 0.24 seconds against 60. "
             "The fast guided filter loses only 0.06 dB; at these small image sizes the GPU is already "
             "limited by overhead, so it only pays off on the CPU and on larger video frames. These numbers "
             "are on all 1,000 SOTS images.")


def sots(deck, n):
    s = new_slide(deck, PAPER)
    heading(s, "BENCHMARK · RESIDE SOTS", "On SOTS, DCP removes too much haze")
    for i, (value, caption, color) in enumerate([("19.86 dB", "indoor PSNR (SSIM 0.859)", INK),
                                                 ("17.07 dB", "outdoor PSNR (SSIM 0.859)", INK),
                                                 ("+6 dB", "patch size 3 → 31, the largest effect", ORANGE)]):
        stat(s, LEFT + i * 555, 296, 523, value, caption, value_color=color)
    picture(s, FIG["ablation"], LEFT, 488, WIDTH, 435)
    page_number(s, n)
    notes(s, "Default settings from the paper: 19.86 dB indoor, 17.07 dB outdoor. For reference, the RESIDE "
             "benchmark reports DCP at 16.62 dB indoor, though implementations differ. The ablation varies "
             "one factor at a time. Larger patches help most. A smaller omega and a larger t0 also raise "
             "PSNR, mostly outdoors; both make the method dehaze less, so DCP is over-dehazing SOTS. We keep "
             "the paper's defaults rather than tuning on the test set.")


def video(deck, n):
    s = new_slide(deck, NIGHT)
    heading(s, "PART 2 · VIDEO", "Four ways to dehaze a video", dark=True)
    text(s, LEFT, 300, WIDTH, 110, "Run frame by frame, DCP flickers: A comes from a few extreme pixels and "
                                   "t from a minimum filter, so both jitter even where the scene does not "
                                   "change.", size=36, color=ON_NIGHT_BODY)
    variants = [("V0", "Per-frame DCP, no temporal handling. The baseline."),
                ("V1", "Exponential moving average on the airlight A."),
                ("V2", "V1, plus an average on t without motion compensation."),
                ("V3", "V1, plus an average on t warped by optical flow, with an occlusion mask.")]
    for i, (name, body) in enumerate(variants):
        x = LEFT + i * 424
        card(s, x, 450, 392, 340, color=NIGHT_CARD)
        text(s, x + 36, 486, 320, 120, name, size=104, color=ON_NIGHT_ACCENT, font=HEAD_FONT, spacing=1.0)
        text(s, x + 36, 620, 320, 160, body, size=28, color=ON_NIGHT_BODY)
    text(s, LEFT, 830, WIDTH, 40, "REVIDE test split: 6 real hazy indoor videos with clean ground truth, "
                                  "284 frames at 960 px width.", size=24, color=ON_NIGHT_BODY)
    page_number(s, n, color=ON_NIGHT_BODY)
    notes(s, "The second half of the project. Per-frame DCP is unstable over time because both estimates come "
             "from extremal statistics. The proposal lists three candidate causes: airlight jitter, "
             "transmission jitter and clipping jitter. We built four variants of increasing sophistication. "
             "V3 is the proposal's main idea: warp the previous transmission with optical flow, blend it in, "
             "and fall back to the per-frame estimate where the flow fails a forward-backward check. All four "
             "use the fast guided filter.")


def diagnosis(deck, n):
    s = new_slide(deck, PAPER)
    heading(s, "FLICKER DIAGNOSIS", "Airlight jitter is the cause we can remove")
    text(s, LEFT, 300, WIDTH, 110, "Per-frame DCP changes 2.3× as much between frames as the clean video "
                                   "does. Where does the excess come from?", size=36)
    cards = [("AIRLIGHT JITTER", "40%", BLUE, "of the excess disappears when A is frozen at its median."),
             ("SMOOTHING t", "+49%", ORANGE, "more excess instead of less; +65% with flow from the clean "
                                             "video, so better flow makes it worse."),
             ("CLIPPING", "4%", INK, "of the remaining flicker sits on the 2% of pixels that flip in or out "
                                     "of clipping.")]
    for i, (label, big, color, body) in enumerate(cards):
        x = LEFT + i * 566
        card(s, x, 450, 534, 350)
        text(s, x + 36, 486, 462, 36, label, size=24, color=MUTED, font=HEAD_FONT)
        text(s, x + 36, 534, 462, 120, big, size=104, color=color, font=HEAD_FONT, spacing=1.0)
        text(s, x + 36, 668, 462, 120, body, size=28)
    page_number(s, n)
    notes(s, "We remove one cause at a time and measure the normalised flicker index, where 1 means as stable "
             "as the clean video. Per-frame DCP is at 2.30, so it adds 1.30 of excess. Freezing A at the "
             "sequence median removes 40 percent of that, and up to two thirds on some sequences. Adding the "
             "flow-warped smoothing of t on top makes flicker worse on every sequence, by 49 percent of the "
             "excess. To rule out bad optical flow, we repeated it with flow computed on the clean video, "
             "which is the alignment our own metric uses: it got worse still, 65 percent. Clipping is minor. "
             "So what is left after freezing A?")


def byhaze(deck, n):
    s = new_slide(deck, PAPER)
    heading(s, "FLICKER DIAGNOSIS · A FROZEN", "The rest is input changes amplified by 1/t")
    picture(s, FIG["byhaze"], LEFT, 296, 978, 600)
    x, w = 1154, 638
    stat(s, x, 320, w, "3.6×", "the clean video’s flicker where haze is densest (t ≈ 0.21)",
         value_color=ORANGE, caption_h=70)
    stat(s, x, 530, w, "1.0×", "where it is lightest (t ≈ 0.52)", value_color=BLUE)
    text(s, x, 720, w, 170, "The hazy input is calmer than the clean video. Recovery divides its changes "
                            "by t, so no smoothing of A or t can remove this.", size=28)
    page_number(s, n)
    notes(s, "With A frozen, the recovery equation gives J change roughly equal to input change divided by t. "
             "We split every pixel by its transmission into quartiles. The hazy input changes less than the "
             "clean video everywhere, about 0.85 times, because haze compresses contrast. After dehazing, "
             "flicker is 3.6 times the clean video's in the haziest quarter and matches it in the clearest. "
             "Pure 1 over t amplification predicts the same trend, a bit higher, partly because the per-frame "
             "t moves with the input and partly cancels the change. Smoothing t removes that cancellation, "
             "which fits V3 making things worse.")


def variants(deck, n):
    s = new_slide(deck, PAPER)
    heading(s, "TEMPORAL VARIANTS · REVIDE", "Only smoothing the airlight reduces flicker")
    picture(s, FIG["variants"], LEFT, 296, 938, 600)
    x, w = 1114, 678
    stat(s, x, 320, w, "−25%", "flicker with V1 at α = 0.9 (2.30 → 1.72), for 0.29 dB of PSNR",
         value_color=BLUE, caption_h=70)
    stat(s, x, 540, w, "26–29 FPS", "V0–V2 on the GPU at 960 px; V3 runs at 4.6 FPS, held back by optical "
                                    "flow on the CPU", caption_h=70)
    text(s, x, 760, w, 130, "V2 adds flicker: unwarped history smears as the camera moves. V3 stays at "
                            "V0’s level.", size=28)
    page_number(s, n)
    notes(s, "Each line is one variant swept over the smoothing coefficient. V1 is the only one that moves "
             "clearly left, to more stable: 25 percent less flicker at alpha 0.9, at a small fidelity cost "
             "because a slow A lags real lighting changes. V2 is worse than doing nothing. V3 fixes V2's "
             "ghosting but gains nothing over V0, exactly as the diagnosis predicted. Note that all dehazed "
             "variants score below the hazy input in PSNR on REVIDE; the failure-case section explains why. "
             "On the GPU, V0 to V2 run in real time.")


def demo(deck, n):
    s = new_slide(deck, PAPER)
    heading(s, "DEMO · REVIDE SEQUENCE E006", "Hazy input against V0, V1 and V3")
    s.shapes.add_movie(str(FIG["demo_video"]), px(LEFT), px(296), px(961), px(640),
                       poster_frame_image=str(FIG["demo_still"]), mime_type="video/mp4")
    x, w = 1137, 655
    card(s, x, 330, w, 130)
    text(s, x + 36, 358, w - 72, 36, "TOP ROW", size=24, color=MUTED, font=HEAD_FONT)
    text(s, x + 36, 400, w - 72, 50, "Hazy input · V0, per-frame DCP", size=28)
    card(s, x, 484, w, 170)
    text(s, x + 36, 512, w - 72, 36, "BOTTOM ROW", size=24, color=MUTED, font=HEAD_FONT)
    text(s, x + 36, 554, w - 72, 90, ["V1, smoothed A", "V3, smoothed A and warped t"], size=28)
    text(s, x, 690, w, 200, "On this clip the flicker index is 3.05 for V0, 2.82 for V3 and 2.11 for V1, "
                            "and V1 halves the brightness swing in the steadiest region (27.4 → 13.1 grey "
                            "levels).", size=24, color=MUTED)
    page_number(s, n)
    notes(s, "Click the video to play it. Each tile is labelled. The colour cast is DCP's known weakness on "
             "this dataset, which is mostly white walls and ceilings: the next section is about exactly that. "
             "On this sequence V1 is clearly the steadiest: its flicker index is 2.11 against 3.05 for V0, and "
             "the brightness of the steadiest region varies half as much. V3 barely improves on V0.")


def failure(deck, n):
    s = new_slide(deck, PAPER)
    heading(s, "PART 3 · FAILURE CASE", "Sky and white walls break the prior")
    picture(s, FIG["sky"], LEFT, 296, WIDTH, 545)
    text(s, LEFT, 870, WIDTH, 40, "SOTS outdoor: 18.6 dB for images under 10% bright and colourless, 14.9 dB "
                                  "at 30% or more (r = −0.43).", size=24, color=MUTED)
    page_number(s, n)
    notes(s, "Bright, colourless surfaces have no dark pixel in any channel, so DCP reads them as dense haze, "
             "sets t near its floor and amplifies them up to ten times: the sky turns dark or blue. We detect "
             "such pixels as those whose darkest channel, relative to the airlight, is at least 0.8. On SOTS "
             "outdoor PSNR falls steadily as these regions grow. Indoors the effect is weaker, and on REVIDE "
             "DCP does poorly on whole frames, not just bright regions.")


def mitigation(deck, n):
    s = new_slide(deck, PAPER)
    heading(s, "MITIGATION · RAISED TRANSMISSION FLOOR", "A targeted floor fixes the failure regions")
    for i, (value, caption, color) in enumerate([
            ("+4.6 dB", "inside detected regions (SOTS outdoor, floor 0.4)", BLUE),
            ("0.02 dB", "largest change elsewhere, same floor", INK),
            ("−1.9 dB", "indoors if the floor is raised everywhere (0.7)", ORANGE)]):
        stat(s, LEFT + i * 555, 296, 523, value, caption, value_color=color)
    picture(s, FIG["floor"], LEFT, 488, WIDTH, 438)
    page_number(s, n)
    notes(s, "The mitigation raises the transmission floor t0 only inside the detected regions, smoothed so "
             "there are no seams. At a floor of 0.4 it lifts PSNR inside those regions from 15.8 to 20.4 dB on "
             "SOTS outdoor and from 11.9 to 16.6 on REVIDE, while the rest of the image changes by at most "
             "0.02 dB. As a control we raised the floor everywhere. That gains even more on SOTS outdoor and "
             "REVIDE, because DCP over-dehazes the whole image there, but indoors it falls to 17.96 dB, below "
             "the 19.86 baseline. So the targeted floor is the safer fix, not the stronger one. Limits: halos "
             "at region edges, and a colour threshold cannot tell a white wall from a hazy coloured one.")


def takeaways(deck, n):
    s = new_slide(deck, STATEMENT)
    text(s, LEFT, 150, WIDTH, 36, "WHAT WE FOUND", size=24, color=ON_BLUE_SOFT, font=HEAD_FONT)
    text(s, LEFT, 198, WIDTH, 80, "Four takeaways", size=56, color=ON_NIGHT, font=HEAD_FONT)
    points = ["The guided filter gives soft-matting quality at about 1% of the cost: 20–30 ms per image on "
              "the GPU.",
              "Airlight jitter is the flicker we can remove: smoothing A (V1) cuts flicker by 25%.",
              "Smoothing t cannot help: what remains is the input’s own changes, amplified by 1/t.",
              "Bright, colourless regions cost up to 3.7 dB; a targeted floor repairs them without side "
              "effects."]
    for i, point in enumerate(points):
        y = 330 + i * 130
        text(s, LEFT, y, 48, 50, str(i + 1), size=36, color=ON_BLUE_SOFT, font=HEAD_FONT)
        text(s, LEFT + 80, y, WIDTH - 80, 110, point, size=36, color=ON_NIGHT)
    text(s, LEFT, 880, WIDTH, 40, "Thank you. Questions?", size=24, color=ON_BLUE_SOFT)
    page_number(s, n, color=ON_BLUE_SOFT)
    notes(s, "To sum up. Single image: refinement matters, and the guided filter is the right choice. Video: "
             "freeze or smooth the airlight; smoothing the transmission, even with perfect flow, does not "
             "help, because the remaining flicker is amplification of the input. Two directions follow: "
             "damping that amplification in dense haze, and moving optical flow to the GPU so V3-style "
             "methods can run in real time. Failure case: the targeted floor is safe; a global floor helps "
             "more only where DCP over-dehazes everything.")


SLIDES = [problem, prior, built, maps, tradeoff, sots, video, diagnosis, byhaze, variants, demo, failure,
          mitigation, takeaways]


def main():
    deck = Presentation()
    deck.slide_width, deck.slide_height = px(1920), px(1080)
    cover(deck)
    for number, build in enumerate(SLIDES, start=2):
        build(deck, number)
    deck.core_properties.title = "Haze Removal via Dark Channel Prior"
    deck.core_properties.author = "Sohail Memon, Kathan Patel, Md Taufique Hussain"
    deck.save(OUT)
    print(f"wrote {OUT} ({len(deck.slides)} slides)")


if __name__ == "__main__":
    main()
