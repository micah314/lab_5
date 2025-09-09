""""
Description: Main function for fairness regularization using logistic regression.
    Sets up all the data and runs the functions in LogisticRegression.py
    Calculates and prints statistics and confusion matrices.
Author: Micah Painter
Date: 29 February 2024
"""

from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import LogisticRegression as lr
import numpy as np
import optparse
import pandas as pd
import matplotlib.pyplot as plt
import sys


#####################################################################
#HELPER FUNCTIONS
#####################################################################

FEATURE_NAMES = ["age", "education-num", "capital-gain", "capital-gain",
                 "capital-loss", "hours-per-week"]

def parse_args():
    """Parse command line arguments (train and test arff files)."""
    parser = optparse.OptionParser(description='run decision tree method')

    parser.add_option('-r', '--train_filename', type='string', help='path to' +\
        ' train arff file')
    parser.add_option('-e', '--test_filename', type='string', help='path to' +\
        ' test arff file')
    parser.add_option('-a', '--alpha', type='float', help='path to' +\
        ' test arff file')
    parser.add_option('-t', '--max_iter', type='int', help='path to' +\
        ' test arff file')

    (opts, args) = parser.parse_args()

    mandatories = ['train_filename', 'test_filename', 'alpha', 'max_iter']
    for m in mandatories:
        if not opts.__dict__[m]:
            print('mandatory option ' + m + ' is missing\n')
            parser.print_help()
            sys.exit()

    return opts

def parse_csv(filename):
    data = pd.read_csv(filename)
    label = pd.read_csv(filename, usecols=["label"])
    sex = pd.read_csv(filename, usecols=["sex"])
    features = pd.read_csv(filename, usecols=FEATURE_NAMES)
    return label, sex, features
    pass


#####################################################################
#MAIN
#####################################################################

def main():
    opts = parse_args()
    label_train, sex_train, features_train = parse_csv(opts.train_filename)
    label_test, sex_test, features_test = parse_csv(opts.test_filename)
    alpha = opts.alpha
    t = opts.max_iter

    # normalize the data
    mean = np.mean(features_train, axis=0)
    stdev = np.std(features_train, axis=0)
    features_train = (features_train - mean) / stdev
    features_test = (features_test - mean) / stdev

    # add ones
    features_train = lr.add_ones(features_train)
    features_test = lr.add_ones(features_test)


    #================================FIND COST AND WEIGHTS==============================
    # runs fit_SGD to find the weights and cost
    #w = lr.fit_SGD(features_train, label_train, alpha=alpha, tmax=t, demographics=sex_train, fair_reg_type=None)
    #w = lr.fit_SGD(features_train, label_train, alpha=alpha, tmax=t, demographics=sex_train, fair_reg_type='demographic_parity')
    w = lr.fit_SGD(features_train, label_train, alpha=alpha, tmax=t, demographics=sex_train, fair_reg_type='error_rate_balance')

    pred = lr.prediction(features_test, w)


    #================================ACCURACY==============================
    # finds accuracy of prediction and prints confusion matrices

    # make the predictions binary using the threshold of 0.5
    for i in range(len(pred)):
        if pred[i] < 0.5:
            pred[i] = 0
        else:
            pred[i] = 1

    # make one set of vectors for the protected class and one for the not protected class
    true_protected = []
    true_unprotected = []
    pred_protected = []
    pred_unprotected = []
    total_protected = 0
    total_unprotected = 0
    demographic_score_numerator = 0
    demographic_score_denominator = 0

    # for each example, see if it's protected and then add its attributes to the corresponding array
    for i in range(len(pred)):
        if sex_test.iloc[i]['sex'] == 1: # if it is protected
            total_protected += 1
            if pred[i] == 1: # to find p(Y^ = 1 | A = 1)
                demographic_score_numerator += 1
            true_protected.append(label_test.iloc[i]['label'])
            pred_protected.append(pred[i])
        else:
            total_unprotected += 1
            if pred[i] == 1: # to find p(Y^ = 1 | A = 0)
                demographic_score_denominator += 1
            true_unprotected.append(label_test.iloc[i]['label'])
            pred_unprotected.append(pred[i])

    # calculate the demographic parity score
    demographic_score_numerator = demographic_score_numerator / len(pred_protected) # total number where predicted 1 and in protected class over total in protected class    
    demographic_score_denominator = demographic_score_denominator / len(pred_protected)
    
    # make and plot two confusion matrices: the first for the protected class and the second for the non-protected class
    cm_protected = confusion_matrix(true_protected, pred_protected)
    disp_protected = ConfusionMatrixDisplay(confusion_matrix=cm_protected)
    disp_protected.plot()
    plt.savefig("figs/protected_err_rate")
    cm_unprotected = confusion_matrix(true_unprotected, pred_unprotected)
    disp_unprotected = ConfusionMatrixDisplay(confusion_matrix=cm_unprotected)
    disp_unprotected.plot()
    plt.savefig("figs/unprotected_err_rate")
    plt.show()

    # find all the false and true positives and negatives
    tn_pro, fp_pro, fn_pro, tp_pro = confusion_matrix(true_protected, pred_protected).ravel()
    tn_unpro, fp_unpro, fn_unpro, tp_unpro = confusion_matrix(true_unprotected, pred_unprotected).ravel()

    # print all the statistics
    print("\nprotected class statistics: ")
    print("\taccuracy: ", (tp_pro + tn_pro) / total_protected) # number correct over total number
    print("\tfpr: ", fp_pro / (fp_pro + tn_pro), "\n\ttpr", tp_pro / (tp_pro + fn_pro))

    print("\nunprotected class statistics: ")
    print("\taccuracy: ", (tp_unpro + tn_unpro) / total_unprotected) # number correct over total number
    print("\tfpr: ", fp_unpro / (fp_unpro + tn_unpro), "\n\ttpr", tp_unpro / (tp_unpro + fn_unpro))
    
    print("\ndisparate impact score: ", demographic_score_numerator / demographic_score_denominator)


main()