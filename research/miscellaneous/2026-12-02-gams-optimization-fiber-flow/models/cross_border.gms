$title Bounded external industrial demand scenario
$if not set inputs $set inputs models/bc-extended.inc
$if not set output $set output results/bc-extended-gams.csv
$include models/fibre_transport_core.gms
