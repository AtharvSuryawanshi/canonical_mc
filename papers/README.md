# papers/

Reference PDFs the project builds on. The PDFs stay local (size and copyright: `papers/*.pdf` is git-ignored); this
list is what is in the folder on the workstations. To rebuild the deck's paper crops
(`presentation/html/sources/*_crops.tex`, `pdflatex`), put the PDF here under the file name below.

| File | Reference | Used for |
|---|---|---|
| `yang2019.pdf` | Yang, G. R., Joglekar, M. R., Song, H. F., Newsome, W. T. & Wang, X.-J. (2019). Task representations in neural networks trained to perform many cognitive tasks. *Nature Neuroscience* 22, 297–306. https://doi.org/10.1038/s41593-018-0310-2 | the 20-task battery (`cmc/task.py`), task-variance clustering, cluster lesions; deck crops `yang2019_crops` |
| `song2016.pdf` | Song, H. F., Yang, G. R. & Wang, X.-J. (2016). Training excitatory-inhibitory recurrent neural networks for cognitive tasks: a simple and flexible framework. *PLoS Computational Biology* 12(2), e1004792. https://doi.org/10.1371/journal.pcbi.1004792 | Dale's-law RNN (`DaleRNN`: sign-constrained weights, E-only readout); deck crop `song2016_crops` |
| `driscoll2024.pdf` | Driscoll, L. N., Shenoy, K. & Sussillo, D. (2024). Flexible multitask computation in recurrent networks utilizes shared dynamical motifs. *Nature Neuroscience* 27, 1349–1363. https://doi.org/10.1038/s41593-024-01668-6 | per-period task variance, fixed points, cluster lesions; deck crops `driscoll2024_crops` |
| `Fakhar2026.pdf` | Fakhar, K. & Astle, D. E. (2026). Embracing the suboptimal organization of the human brain. *Trends in Cognitive Sciences* (Opinion). | multi-objective trade-offs (Pareto view of rate and wiring costs); deck crop `fakhar2026_crops` |

Titles, authors and journals are from the first page of each PDF. Check volume and page numbers against the
publisher before citing them in a write-up.
