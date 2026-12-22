import cplex
from docplex.mp.model import Model

print("CPLEX version:", cplex.Cplex().get_version())

N = 2000

with Model(name="Academic_License_Test") as model:
    x = model.binary_var_list(N, name="x")

    model.maximize(model.sum(x))

    model.add_constraint(model.sum(x) <= 1500)

    solution = model.solve(log_output=True)

    if solution is not None:
        print("\nCPLEX academic license test: PASSED")
        print("Variables:", model.number_of_variables)
        print("Objective:", solution.objective_value)
    else:
        print("Solve failed:", model.solve_details)
