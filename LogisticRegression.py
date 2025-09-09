""""
Description: Helper functions for logistic regression. Mainly used to find weights on a given input
and to predict y values for a testing set using that weight vector.
Author: Micah Painter
Date: 29 February 2024
"""

import math
import numpy as np
from sklearn.utils import shuffle


def add_ones(X):
    '''
    adds a column of ones to the given X
    returns X with the added ones
    '''
    ones = np.ones((len(X),1))
    X_aug = np.concatenate((ones,X), axis=1)
    return X_aug


def logistic(x,weights):
    '''
    computes the equation 1/1+e^(-x*w), the logistic function
    returns the result
    '''
    z = np.dot(x,weights)
    return 1/(1 + pow(math.e,-z))

def costJ(X, y, w, demographics=None, fair_reg_type=None) :
    """
    calculates the loss/cost function
    uses the below equation to do so
    returns to calculated cost
    """

    # These are the functions we will be implementing:
    # costJ = J + R(hw, D)
    # J = -y log h(x) - (1-y) log(1 - h(x))
    # H(x) = 1/(1+e^-w*x)
    # R(hw, D) = 1 - 1/|Do| sum over x in Do of hw(x)


    # to calculate the cost (J)
    num_X_rows = X.shape[0]
    cost = 0
    for i in range(num_X_rows):
        cost_to_add = 0
        H_of_x = logistic(X[i], w)
        yi = y.iloc[i]['label']

        # function split into two parts so that we don't take the log of 0
        if H_of_x != 1:
            cost_to_add = - (1 - yi) * np.log (1 - H_of_x)
        if H_of_x != 0:
            cost_to_add = cost_to_add + -yi * np.log(H_of_x)

        cost = cost + cost_to_add # update cost


    # update cost for demographic parity
    if fair_reg_type == 'demographic_parity':
        # to calculate R(hw, D) for demographic parity; we will add this to the cost
        summation_cost = 0
        num_protected = 0
        # for each row, check if it's a protected class
        for i in range(num_X_rows):
            H_of_x = logistic(X[i], w)
            if demographics.iloc[i]['sex'] == 1: # demographics is our protected class column of data, so if it's part of the protected group
                # update the total number in the protected class and the additional cost
                num_protected += 1 # update the total number in the protected group
                summation_cost = summation_cost + H_of_x
        
        cost = cost + 1 - (summation_cost / num_protected) # cost + 1 - 1/|Do| * sum(hw(x))

    # update cost for error rate balance
    if type(fair_reg_type) == str and not fair_reg_type == 'demographic_parity':
        # to calculate R(hw, D) for error rate balance; we will add this to the cost
        summation_cost = 0
        num_protected = 0
        # for each row, check if it's a protected class
        for i in range(num_X_rows):
            H_of_x = logistic(X[i], w)
            if demographics.iloc[i]['sex'] == 1 and y.iloc[i]['label'] == 1: # if it's the protected group and has a true label of 1
                # update the total number in the protected class and the additional cost
                num_protected += 1 # update the total number in the protected group
                summation_cost = summation_cost + H_of_x
        
        cost = cost + 1 - (summation_cost / num_protected) # cost + 1 - 1/|Do| * sum(hw(x))


    return cost





def fit_SGD(X, y, alpha=0.02, eps=1, tmax=10000, demographics=None, fair_reg_type=None):
    """
    SGD solution given an X matrix and y vector
    optionally can also take in alpha, epsilon, and tmax values
    calls the function to plot the SGD solution over number of iterations
    if it converges to a w vector, return w
    else, return null
    """

    # keeps track of the number of rows and columns
    num_X_columns = X.shape[1]
    num_X_rows = X.shape[0]

    num_iterations = 0

    # prints the given inputs
    print("\nfit_SGD inputs:\n", "alpha:", alpha, "    epsilon:", eps, "    tmax:", tmax)

    # creates a matrix of zeros the size of our desired w matrix
    w = np.zeros((num_X_columns))

    # initialize more more variables
    counter = 0
    x_axis_iterations = []
    y_axis_cost = []
    old_w = w

    while counter < tmax: # will keep going until breaks out of loop or we hit tmax

        # shuffle the data
        X, y = shuffle(X, y)

        # update alpha every 500 times so that it converges better
        if np.mod(num_iterations, 500) == 0:
            # print("new alpha: ", alpha)
            alpha = alpha / 2

        num_iterations += 1

        # calculate |Do| for demographic parity
        if fair_reg_type == 'demographic_parity':
            num_in_protected_group = 0

            # calculate |Do|, the number in the protected group
            for i in range(num_X_rows):
                if demographics.iloc[i]['sex'] == 1:
                    num_in_protected_group += 1

        # calculate |Do| for error rate balance
        if type(fair_reg_type) == str and not fair_reg_type == 'demographic_parity':
            num_in_protected_group = 0

            # calculate |Do|, the number in the protected group
            for i in range(num_X_rows):
                if demographics.iloc[i]['sex'] == 1 and y.iloc[i]['label'] == 1: # in protected group and has a true label of 1
                    num_in_protected_group += 1

        for i in range(num_X_rows): # will calculate a new w for each row of X
            # will use the equation w <-- w - a(w . xi - yi)xi to calculate the next w
            xi = X[i]
            dot_xi = logistic(xi, w)
            yi = y.iloc[i]['label'] #y[i]
            scalar = alpha * (dot_xi - yi)
            w = w - (scalar * xi)


            # for demogrpahic parity, if it is a protected class, also add on the extra function
            if fair_reg_type == 'demographic_parity':

                if demographics.iloc[i]['sex'] == 1: # if it's a protected class
                    # also add to w 
                    hx = logistic(X[i], w)
                    inside = hx * (1 - hx) * xi
                    w = w + alpha * inside / num_in_protected_group


            # for error rate balance, if it is a protected class and has a true label of 1, also add on the extra function
            if type(fair_reg_type) == str and not fair_reg_type == 'demographic_parity':

                if demographics.iloc[i]['sex'] == 1 and y.iloc[i]['label'] == 1: # if it's a protected class and has a true label of 1
                    # also add to w 
                    hx = logistic(X[i], w)
                    inside = hx * (1 - hx) * xi
                    w = w + alpha * inside / num_in_protected_group
        

        w_cost = costJ(X, y, w, demographics, fair_reg_type) # this is the cost of our updated w
        old_w_cost = costJ(X, y, old_w, demographics, fair_reg_type) # this is the cost of our previous iteration of w

        # these values are updated so that we can graph the cost over iterations
        x_axis_iterations.append(counter)
        y_axis_cost.append(w_cost)

        counter = counter + 1 # update counter after each iteration

        # find the cost difference and compare it to epsilon to decide if we've hit our optimum weights
        cost_difference = abs(old_w_cost - w_cost)
        # print(cost_difference)
        if cost_difference < eps and cost_difference > 0:
            print("\nnum iterations:\n", num_iterations)
            print("\nSGD weights:\n", w)
            print("\nSGD cost:\n", w_cost)
            return w #return the correct weights
        
        # if we didn't get the correct w value, w becomes old_w
        old_w = w

    # this will only happen if no optimal w is found      
    print("\nno w found")
    return # will not return anything

# testing
def prediction(X,weights):
    '''
    for testing, use the X and the weights calculated by fit_SGD to predict an array of y values
    returns an array of predicted y values
    '''
    y_pred = np.array([logistic(x,weights) for x in X])
    return y_pred
