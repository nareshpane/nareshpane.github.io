$title British Columbia domestic forest fibre network
$if not set inputs $set inputs models/bc-domestic.inc
$if not set output $set output results/bc-domestic-gams.csv
$include models/fibre_transport_core.gms
