def final_grade(scores, weights):
    # scores: one per piece of work, e.g. [80, 90, 70]
    # weights: how much each one counts, e.g. [20, 30, 50]
    # return one final grade
    s=0
    for i in range(len(scores)):
        s+= scores[i] * weights[i]
    return s/sum(weights)
