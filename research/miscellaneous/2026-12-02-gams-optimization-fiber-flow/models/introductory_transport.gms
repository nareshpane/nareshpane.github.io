$title Two sawmills and two pulp mills
Sets i /sawmillA, sawmillB/, j /pulpA, pulpB/;
Parameters s(i) /sawmillA 40, sawmillB 60/, d(j) /pulpA 55, pulpB 45/;
Table c(i,j) CAD per ODMT
           pulpA pulpB
sawmillA       4     9
sawmillB       8     3;
Positive Variable x(i,j);
Variable z;
Equations supply(i), demand(j), objective;
supply(i).. sum(j,x(i,j)) =l= s(i);
demand(j).. sum(i,x(i,j)) =e= d(j);
objective.. z =e= sum((i,j), c(i,j)*x(i,j));
Model example /all/;
option lp=cplex;
solve example using lp minimizing z;
abort$(example.solvestat <> 1 or example.modelstat <> 1) 'Solve failed';
abort$(abs(z.l-415)>1e-6) 'Unexpected objective';
display z.l, x.l, supply.m, demand.m;
