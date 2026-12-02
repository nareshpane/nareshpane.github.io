$title Integer truckloads for a fixed level of network service
$if not set inputs $set inputs models/bc-domestic.inc
$if not set target $abort "Provide --target=ODMT from the continuous optimum"
$if not set output $set output results/integer-trucking.csv
$include %inputs%

Positive Variable x(a) ODMT;
Integer Variable trips(a);
Variable z CAD;
Equations source(i,k), receiver(j,k), load(a), throughput, expenditure;
source(i,k)$s(i,k).. sum(a$akSource(a,i,k), x(a)) =l= s(i,k);
receiver(j,k)$d(j,k).. sum(a$akDestination(a,j,k), x(a)) =l= d(j,k);
load(a).. x(a) =l= payload(a) * trips(a);
throughput.. sum(a, x(a)) =e= %target%;
expenditure.. z =e= sum(a, freight(a)*payload(a)*trips(a));
x.up(a) = capacity(a);
trips.up(a) = ceil(capacity(a)/payload(a));
Model wholeTrips /source,receiver,load,throughput,expenditure/;
option mip = cplex, optcr = 0.00001, reslim = 60;
solve wholeTrips using mip minimizing z;
abort$(wholeTrips.solvestat <> 1 or (wholeTrips.modelstat <> 1 and wholeTrips.modelstat <> 8)) 'MIP failed';
File output /'%output%'/;
put output 'arc,ODMT,trips' /;
loop(a, put a.tl:0 ',' x.l(a):0:8 ',' trips.l(a):0:0 /;);
put 'objective,' z.l:0:8 ',0' /;
put 'objective_bound,' wholeTrips.objest:0:8 ',0' /;
put 'model_status,' wholeTrips.modelstat:0:0 ',0' /;
putclose output;
