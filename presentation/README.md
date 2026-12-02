# Presentation

| File | What it is |
|---|---|
| `DCP_Dehazing_Presentation.pptx` | The final presentation: 15 editable slides with speaker notes; slide 12 plays the E006 demo video |
| `DCP_Dehazing_Presentation.pdf` | The same slides as a PDF (the video shows as a still frame) |
| `build_deck.py` | Builds the `.pptx` from the results and figures |
| `assets/` | Images made for the slides: the cover split, the sky-failure rows and the demo video's still frame |
| `deck/` | Source of the online version of the deck (claude.ai Slides) |

## Rebuilding

The slides use figures from `results/`, so regenerate those first if the numbers change
(`python scripts/run_all.py`, or just `python scripts/make_figures.py`). Then:

```bash
pip install python-pptx
python presentation/build_deck.py
```

To export the PDF, open the `.pptx` in PowerPoint and use File › Export › PDF, or run this in
PowerShell on Windows (`32` is PowerPoint's PDF format):

```powershell
$ppt = New-Object -ComObject PowerPoint.Application
$deck = $ppt.Presentations.Open("$PWD\presentation\DCP_Dehazing_Presentation.pptx", -1, 0, 0)
$deck.SaveAs("$PWD\presentation\DCP_Dehazing_Presentation.pdf", 32)
$deck.Close(); $ppt.Quit()
```

The slides use Segoe UI, which ships with Windows; on other systems PowerPoint substitutes a similar
font. The PDF embeds it.
