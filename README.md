# embed-lsj

Embeddings of the English translations in the Liddell–Scott–Jones
*Greek-English Lexicon*.

Two scripts, two outputs.

## Output

| file | one row per | rows |
|---|---|---|
| `out/full.csv` | Greek word, all meanings joined | 90,900 |
| `out/split.csv` | individual meaning | 262,514 |

Both have the columns `id, word, meaning`. After embedding, an `embedding`
column is appended.

```csv
id,word,meaning
n65097,μάρτυς,witness; witnesses; martyr; in aspect      <- full.csv
```
```csv
id,word,meaning
n65097,μάρτυς,witness                                    <- split.csv
n65097,μάρτυς,witnesses
n65097,μάρτυς,martyr
n65097,μάρτυς,in aspect
```

`id` is the LSJ entry id, so any row can be looked back up in the dictionary.
It is shared between the two files: the `full.csv` row for `n65097` is exactly
its `split.csv` rows joined with `; `.

## Run

```bash
git clone --depth 1 https://github.com/gcelano/LSJ_GreekUnicode.git \
    data/raw/LSJ_GreekUnicode      # ~254 MB of TEI XML

python src/extract.py              # ~6 s  -> out/full.csv, out/split.csv
python src/embed.py --download     # once  -> models/
python src/embed.py                # GPU   -> out/*_embedded.csv
```

### On LUMI

Compute nodes have no outbound internet, so everything that downloads runs on a
login node. Extraction is CPU-only and takes seconds, so it belongs there too —
only the encode needs a GPU.

```bash
# login node
module use /appl/local/csc/modulefiles && module load pytorch
git clone --depth 1 https://github.com/gcelano/LSJ_GreekUnicode.git data/raw/LSJ_GreekUnicode
python src/extract.py          # -> out/full.csv, out/split.csv
python src/embed.py --download # -> models/bge-small-en-v1.5/

# batch
sbatch run_lumi.sh
```

The model is downloaded into `models/` and loaded from that folder by path, so
the compute node needs no network and no HuggingFace cache.

No venv needed: `extract.py` is pure standard library, and `embed.py` uses only
torch and transformers, both of which are in the module. Never `pip install
torch` on LUMI — you would get the CUDA build, which cannot drive an MI250.

`pick_device()` returns `cuda` on LUMI: ROCm uses the same torch API, so the
MI250 needs no special handling.

## Notes on the data

**Source.** Perseus LSJ (9th ed., 1940) in TEI XML, Betacode converted to Greek
Unicode by Giuseppe Celano: <https://github.com/gcelano/LSJ_GreekUnicode>
(CC BY-SA). The 1996 Revised Supplement is under copyright and is not in any
freely redistributable dataset.

**Where the meanings come from.** LSJ's own translations, in `<tr>` elements.
Citations, Greek quotations and morphology are dropped. Each `<tr>` is split on
commas and semicolons, because LSJ uses those to separate alternative wordings
(`shut off, cut off` → two meanings).

**Half the dictionary is trivial.** 50.9% of words have exactly one meaning, so
their `full.csv` and `split.csv` rows are identical. The median is 1, the mean
2.9, and the maximum is λύω with 199.

**LSJ's sense numbering is discarded.** Entries nest up to four levels deep
(`A → I → 2 → b`), but that is page layout, not meaning, so it is flattened
away. Meanings stay in dictionary order.

**Embeddings.** `BAAI/bge-small-en-v1.5`, 384 dimensions, L2-normalized, written
as space-separated floats — so cosine similarity between two rows is their dot
product. Override with `--model`.

**Known noise.** Some `<tr>` elements are not really glosses: Latin cognates in
etymologies (`solvo`, `solūtus` under λύω) and fragments of translated
quotations (`he that shall deliver`). Grammatical entries also produce artifacts
(`nˆ`, `sm`). Small, but present in `split.csv`.
