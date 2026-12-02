$title Annual multi-product forest fibre transport
* Run a provincial or scenario entry point from the project root.
$if not set inputs $abort "Supply --inputs=path/to/generated.inc"
$if not set output $set output results/gams.csv
$include %inputs%

Positive Variable x(a) Annual shipment in oven-dry metric tonnes;
Variables
    served       Aggregate demand served in ODMT
    z            Generalized annual transportation expenditure in CAD;

Equations source(i,k), receiver(j,k), throughput, expenditure;
source(i,k)$s(i,k).. sum(a$akSource(a,i,k), x(a)) =l= s(i,k);
receiver(j,k)$d(j,k).. sum(a$akDestination(a,j,k), x(a)) =l= d(j,k);
throughput.. served =e= sum(a, x(a));
expenditure.. z =e= sum(a, objectiveCost(a) * x(a));
x.up(a) = capacity(a);
x.lo(a) = retained(a);

Model fibre /source, receiver, throughput, expenditure/;
option lp = cplex, optcr = 0, limrow = 0, limcol = 0, solprint = off;
solve fibre using lp maximizing served;
abort$(fibre.solvestat <> 1 or fibre.modelstat <> 1) 'Maximum-throughput solve failed';
served.fx = served.l;
solve fibre using lp minimizing z;
abort$(fibre.solvestat <> 1 or fibre.modelstat <> 1) 'Minimum-expenditure solve failed';

File export /'%output%'/;
export.nd = 10;
export.pw = 220;
put export;
put 'record,id,fibre,level,marginal' /;
put 'status,model,,' fibre.modelstat:0:0 ',0' /;
put 'status,solver,,' fibre.solvestat:0:0 ',0' /;
put 'status,iterations,,' fibre.iterusd:0:0 ',0' /;
put 'status,equations,,' fibre.numequ:0:0 ',0' /;
put 'status,variables,,' fibre.numvar:0:0 ',0' /;
put 'status,solver_seconds,,' fibre.resusd:0:6 ',0' /;
put 'total,objective,,' z.l:0:8 ',0' /;
put 'total,physical_freight,,' (sum(a, freight(a) * x.l(a))):0:8 ',0' /;
put 'total,served,,' served.l:0:8 ',' served.m:0:8 /;
loop(a, put 'arc,' a.tl:0 ',,' x.l(a):0:8 ',' x.m(a):0:8 /;);
loop((i,k)$s(i,k), put 'source,' i.tl:0 ',' k.tl:0 ',' source.l(i,k):0:8 ',' source.m(i,k):0:8 /;);
loop((j,k)$d(j,k), put 'receiver,' j.tl:0 ',' k.tl:0 ',' receiver.l(j,k):0:8 ',' receiver.m(j,k):0:8 /;);
putclose export;
