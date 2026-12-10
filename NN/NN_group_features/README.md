# Neural-network part (group's 285 features)

PDFs: NN_report.pdf (5-page write-up), NN_slides.pdf (9 slides), NN_speech.pdf (5-min script + Q&A).
LaTeX sources: NN_report.tex, NN_slides.tex, NN_speech.tex; they \input gen/*.tex and use figs/*.pdf.
Compile with `tectonic -X compile <file>.tex` (or xelatex; fonts: Palatino, Helvetica Neue).

Code (copies in code/, originals in ../src), run from the project root in order:
1. python src/s14_group_features.py              # rebuild the 285 features -> cache/group_features.parquet
2. python src/s12_nn.py --models mlp --featset group --mlp_drop 0.5 --mlp_wd 1e-2 --mlp_lr 3e-4 --tag _gmlp
   (seeds: add --folds final --seed 1 --tag _gmlp_seed1, likewise seed 2;
    untuned baseline: --featset group --tag _gmlp_noreg)
3. python src/s12_nn.py --models cnn --tag _cnn  # raw-sequence CNN (does not use the 285 features)
4. python src/s15_group_reference.py             # Ridge + XGBoost on the same 285 features
5. python src/s16_group_nn_report.py             # numbers, tables, figures for the LaTeX files

Memory: features are kept in an on-disk memmap (cache/group_X.npy) and standardised in column
blocks (src/grp_io.py); Ridge uses block-accumulated normal equations and XGBoost a streaming
QuantileDMatrix. Peak RSS ~3 GB per process. Run the steps one at a time.
