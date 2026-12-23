def best_slope(xs, ys):
    # xs, ys: the points, point i is (xs[i], ys[i])
    # return the slope of the line y = slope * x that fits them best
    s1 = 0
    s2 = 0
    for i in range(len(xs)):
        s1+= xs[i] * ys[i]
        s2+= xs[i]**2
    return s1/s2
