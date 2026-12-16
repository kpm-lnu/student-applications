# pdfLaTeX (same engine as the previous coursework), output in build/, SyncTeX on.
$pdf_mode = 1;
$out_dir = 'build';
$pdflatex = 'pdflatex -synctex=1 -interaction=nonstopmode -file-line-error %O %S';
$max_repeat = 6;
