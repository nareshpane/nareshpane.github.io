$title Ontario domestic forest fibre network
$if not set inputs $set inputs models/on-domestic.inc
$if not set output $set output results/on-domestic-gams.csv
$include models/fibre_transport_core.gms
