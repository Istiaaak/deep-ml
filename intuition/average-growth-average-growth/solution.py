def average_growth(factors):
    # factors: one per year, e.g. [1.5, 0.5] is +50% then -50%
    # return one yearly factor that stands for all the years
    s=1
    for i in factors:
        s*=i
    return s ** (1/len(factors))
