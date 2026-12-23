def wrongness(forecast, actual):
    # forecast, actual: temperatures, one per day
    # return how wrong the forecast was (0 = perfect)
    s = 0
    for i in range(len(forecast)):
        s+= abs((forecast[i] - actual[i])**2)
    return s/len(forecast)
