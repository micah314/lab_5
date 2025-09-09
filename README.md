[![Review Assignment Due Date](https://classroom.github.com/assets/deadline-readme-button-24ddc0f5d75046c5622901739e7c5dd533143b0c8e959d652212380cedb1ea36.svg)](https://classroom.github.com/a/sGYR5Xe6)
[![Open in Visual Studio Code](https://classroom.github.com/assets/open-in-vscode-718a45dd9cf7e7f842a935f5ebbe5719a5e09af4491e668f4dbf3b35d5cca122.svg)](https://classroom.github.com/online_ide?assignment_repo_id=14006813&assignment_repo_type=AssignmentRepo)
## CS 360 Lab 6 - Advanced Logistic Regression and Fairness Regularization

Name 1: Micah Painter

Name 2 (optional):

Number of Late Days using for this lab: None

---

### Analysis Questions

1. What do you notice about the 6 resulting confusion matrices and how they compare?
    The 6 resulting confusion matrices were very similar, with the accuracy even going up sometimes between no regularization and demographic parity and error rate (see #Data below). Theoretically this would not happen.
    The goal of demographic parity and error rate balance are to make two groups treated more fairly, in affect trying to minimize systemic biases that were already present in the data. As such, it would make sense for the accuracy to go down on the four confusion matrices that are regularized. Furthermore, the disparate impact score should decrease when regularizing because it is accounting specifically for that metric, meaning that we have less of a disparate impact in the data.

2. Which model version would you choose if your goal was to identify high earners for an IRS tax audit? Why?
    I would use the not regularized model because, theoretically, that one has the highest accuracy. Here's I'm assuming that identifying high earners is just based on financial statistics and not demographic groups like race or sex, though I don't actually know that much about taxes. But in this case, we would not have any demographic group we would need to categorize as "protected" and thus we would want to optimize accuracy over disparate impact score. 

3. What about if your goal was to determine what someone should be paid? Why?
    The purpose of the regression is to undo some biases in data, meaning that those are the more "fair" models. We would want to determine what someone should be paid regardless of these biases in the data, meaning that we should use either demographic parity or error rate balance. Since our disparate impact score is based off of demographic parity, I would use that one specifically to determine what someone should be paid.

### Data

No regularization:
    protected class statistics:
            accuracy:  0.8885814425382771
            fpr:  0.049886151935417095
            tpr 0.3847457627118644

    unprotected class statistics:
            accuracy:  0.7733885819521179
            fpr:  0.06430825881115203
            tpr 0.39434889434889436

    disparate impact score:  0.2639593908629442

Demographic Parity:
    protected class statistics:
            accuracy:  0.8911639918834163
            fpr:  0.04595321879528048
            tpr 0.376271186440678

    unprotected class statistics:
            accuracy:  0.7739410681399632
            fpr:  0.060362966859547604
            tpr 0.386977886977887

    disparate impact score:  0.25828970331588136

Error Rate Balance:
    protected class statistics:
            accuracy:  0.8909795240730493
            fpr:  0.04367625750362244
            tpr 0.3559322033898305

    unprotected class statistics:
            accuracy:  0.7727440147329651
            fpr:  0.057864281956864806
            tpr 0.37714987714987713

    disparate impact score:  0.25239808153477217

---

### Lab Questionnaire

(None of your answers below will affect your grade; this is to help refine lab assignments in the future)

1. Approximately, how many hours did you take to complete this lab? (provide your answer as a single integer on the line below)
    9

2. How difficult did you find this lab? (1-5, with 5 being very difficult and 1 being very easy)
    4

3. Describe the biggest challenge you faced on this lab:
    I don't think my regularization works because I'm not getting lower accuracy, so figuring out what that happens is the biggest challenge I faced.
