from ipywidgets import *
import mixture_tests as tests
import matplotlib.pyplot as plt
import matplotlib.patches as pat
from scipy.stats import norm
import os
import numpy as np
from helper_functions import *
import numpy as np
import time
from helper_functions import *


def get_initial_means(array, k):
    """
    Picks k random points from the 2D array
    (without replacement) to use as initial
    cluster means

    params:
    array = numpy.ndarray[numpy.ndarray[float]] - m x n | datapoints x features

    k = int

    returns:
    initial_means = numpy.ndarray[numpy.ndarray[float]]
    """

    indices = np.random.choice(np.shape(array)[0], k , replace=False)
    initial_means = array[indices]
    return initial_means


def k_means_step(X, k, means):
    """
    A single update/step of the K-means algorithm
    Based on a input X and current mean estimate,
    predict clusters for each of the pixels and
    calculate new means.
    params:
    X = numpy.ndarray[numpy.ndarray[float]] - m x n | pixels x features (already flattened)
    k = int
    means = numpy.ndarray[numpy.ndarray[float]] - k x n

    returns:
    (new_means, clusters)
    new_means = numpy.ndarray[numpy.ndarray[float]] - k x n
    clusters = numpy.ndarray[int] - m sized vector
    """

#     Based on a input X and current mean estimate,
#     predict clusters for each of the pixels and
    result_np_arrays = []
    for each_mean in means:
        e_distance = np.linalg.norm(X-each_mean, axis=1)
        result_np_arrays.append(e_distance)
        # print(e_distance)

    result = np.array(result_np_arrays)
    clusters = result.argmin(axis=0)
    # print(clusters)
#     calculate new means.
    new_means = []
    for i in range(k):
        new_means.append(np.mean(X[np.where(clusters == i)], axis=0))

    # print(new_means)
    return np.array(new_means), clusters

def k_means_segment(image_values, k=3, initial_means=None):
    """
    Separate the provided RGB values into
    k separate clusters using the k-means algorithm,
    then return an updated version of the image
    with the original values replaced with
    the corresponding cluster values.

    params:
    image_values = numpy.ndarray[numpy.ndarray[numpy.ndarray[float]]] - r x c x ch
    k = int
    initial_means = numpy.ndarray[numpy.ndarray[float]] or None

    returns:
    updated_image_values = numpy.ndarray[numpy.ndarray[numpy.ndarray[float]]] - r x c x ch
    """
    # Separate the provided RGB values into k separate clusters using the k-means algorithm

    data_set = np.concatenate(image_values, axis=0, out=None)
    if initial_means is None:
        initial_means = get_initial_means(data_set, k)
    previous_clusters = None

    while True:
        new_means, clusters = k_means_step(data_set, k, initial_means)
        if np.array_equal(clusters, previous_clusters):
            new_set = np.copy(data_set)
            # updated version of the image with the original values replaced with the corresponding cluster values
            for index, each_means in enumerate(new_means):
                indices = np.where(clusters == index)
                new_set[indices] = each_means

            break
        initial_means = new_means
        previous_clusters = clusters

    result = np.array(new_set).reshape(image_values.shape)

    return result


def initialize_parameters(X, k):
    """
    Return initial values for training of the GMM
    Set component mean to a random
    pixel's value (without replacement),
    based on the mean calculate covariance matrices,
    and set each component mixing coefficient (PIs)
    to a uniform values
    (e.g. 4 components -> [0.25,0.25,0.25,0.25]).

    params:
    X = numpy.ndarray[numpy.ndarray[float]] - m x n
    k = int

    returns:
    (MU, SIGMA, PI)
    MU = numpy.ndarray[numpy.ndarray[float]] - k x n
    SIGMA = numpy.ndarray[numpy.ndarray[numpy.ndarray[float]]] - k x n x n
    PI = numpy.ndarray[float] - k x 1
    """

    # Set component mean to a random pixel's value (without replacement)
    indices = np.random.choice(np.shape(X)[0], k, replace=False)
    means = X[indices]
    # based on the mean calculate covariance matrices
    # Sigma = E[XXT] − µµT

    covariances = []
    for each_mean in means:
        Y = X - each_mean
        h, w = X.shape
        sigma = Y.T @ Y / h
        covariances.append(sigma)

    coefficients = np.full((k, 1), 1/k)

    return means, np.array(covariances), coefficients


def compute_sigma(X, MU):
    """
    Calculate covariance matrix, based in given X and MU values

    params:
    X = numpy.ndarray[numpy.ndarray[float]] - m x n
    MU = numpy.ndarray[numpy.ndarray[float]] - k x n

    returns:
    SIGMA = numpy.ndarray[numpy.ndarray[numpy.ndarray[float]]] - k x n x n
    """
    # # Sigma = E[XXT] − µµT
    covariances = []
    for each_mean in MU:
        Y = X - each_mean
        h, w = X.shape
        x1 = Y.T @ Y / h
        covariances.append(x1)

    # Y = X - MU
    # h, w = X.shape
    # x1 = Y.T @ Y / h

    return np.array(covariances)

#export
def prob(x, mu, sigma):
    """Calculate the probability of a single
    data point x under component with
    the given mean and covariance.
    # NOTE: there is nothing to vectorize here yet,
    # it's a simple check to make sure you got the
    # multivariate normal distribution formula right
    # which is given by N(x;MU,SIGMA) above

    params:
    x = numpy.ndarray[float] or numpy.ndarray[numpy.ndarray[float]]
    mu = numpy.ndarray[float]
    sigma = numpy.ndarray[numpy.ndarray[float]]

    returns:
    probability = float
    """
    # print(mu, sigma)
    factor = 1 / (((2 * np.pi) ** (len(mu) / 2)) * (np.linalg.det(sigma) ** (1 / 2)))
    if x.ndim > 1:
        Y = x - mu

        # if len(x) > 1000:
        #     new_arrays = np.array_split(Y, 1)
        # else:
        #     new_arrays = np.array_split(Y, 1)
        #
        # new_list = []
        # for each_array in new_arrays:
            # p1 = each_array.dot(np.linalg.inv(sigma))
            # p2 = each_array.dot(p1.T)
            # r = np.exp((-1 / 2) * p2.diagonal())
            # t1 = each_array.dot(each_array.dot(np.linalg.inv(sigma)).T)
            # print(t1)
            # r = np.exp((-1 / 2) * (each_array.dot(each_array.dot(np.linalg.inv(sigma)).T)).diagonal())
            # print(r)
            # r = np.exp((-1 / 2) * (np.linalg.multi_dot([each_array,np.linalg.inv(sigma), each_array.T], out=None)).diagonal())
        r = np.exp((-1 / 2) * (Y * (np.linalg.inv(sigma).dot(Y.T)).T).sum(-1))
        # print(r)
        result = factor * r
    else:
        exponent = (-1 / 2) * ((x - mu).T.dot(np.linalg.inv(sigma))).dot((x - mu))
        result = float(factor * np.exp(exponent))

    # print(result)
    return result


def E_step(X, MU, SIGMA, PI, k):
    """
    E-step - Expectation
    Calculate responsibility for each
    of the data points, for the given
    MU, SIGMA and PI.

    params:
    X = numpy.ndarray[numpy.ndarray[float]] - m x n
    MU = numpy.ndarray[numpy.ndarray[float]] - k x n
    SIGMA = numpy.ndarray[numpy.ndarray[numpy.ndarray[float]]] - k x n x n
    PI = numpy.ndarray[float] - k x 1
    k = int

    returns:
    responsibility = numpy.ndarray[numpy.ndarray[float]] - k x m
    """
    numerators = []

    for i in range(k):
        # print("loop:", i)
        numerator = PI[i] * prob(X, MU[i], SIGMA[i]) # array of m * 1
        # print(numerator.shape)
        numerators.append(numerator)

    responsibilities = np.array(numerators) / np.sum(numerators, axis=0)

    return np.array(responsibilities)


def M_step(X, r, k):
    """
    M-step - Maximization
    Calculate new MU, SIGMA and PI matrices
    based on the given responsibilities.

    params:
    X = numpy.ndarray[numpy.ndarray[float]] - m x n
    r = numpy.ndarray[numpy.ndarray[float]] - k x m
    k = int

    returns:
    (new_MU, new_SIGMA, new_PI)
    new_MU = numpy.ndarray[numpy.ndarray[float]] - k x n
    new_SIGMA = numpy.ndarray[numpy.ndarray[numpy.ndarray[float]]] - k x n x n
    new_PI = numpy.ndarray[float] - k x 1
    """

    means = []
    for each_r in r:
        s = X * each_r[:, None]
        new_mean = np.sum(s, axis=0)/np.sum(each_r)
        means.append(new_mean)

    covariances = []
    for index, each_mean in enumerate(means):
        Y = X - each_mean
        sigma = Y.T @ (Y * r[index][:, None]) / np.sum(r[index])
        covariances.append(sigma)

    pi = np.sum(r, axis=1)/len(X)

    return means, covariances, pi


def likelihood(X, PI, MU, SIGMA, k):
    """Calculate a log likelihood of the
    trained model based on the following
    formula for posterior probability:

    log(Pr(X | mixing, mean, stdev)) = sum((n=1 to N), log(sum((k=1 to K),
                                      mixing_k * N(x_n | mean_k,stdev_k))))

    Make sure you are using natural log, instead of log base 2 or base 10.

    params:
    X = numpy.ndarray[numpy.ndarray[float]] - m x n
    MU = numpy.ndarray[numpy.ndarray[float]] - k x n
    SIGMA = numpy.ndarray[numpy.ndarray[numpy.ndarray[float]]] - k x n x n
    PI = numpy.ndarray[float] - k x 1
    k = int

    returns:
    log_likelihood = float
    """
    numerators = []
    for i in range(k):
        # print("loop:", i)
        numerator = PI[i] * prob(X, MU[i], SIGMA[i]) # array of m * 1
        # print(numerator.shape)
        numerators.append(numerator)

    log_likelihood = np.sum(np.log(np.sum(numerators, axis=0)))
    return log_likelihood


def train_model(X, k, convergence_function, initial_values = None):
    """
    Train the mixture model using the
    expectation-maximization algorithm.
    E.g., iterate E and M steps from
    above until convergence.
    If the initial_values are None, initialize them.
    Else it's a tuple of the format (MU, SIGMA, PI).
    Convergence is reached when convergence_function
    returns terminate as True,
    see default convergence_function example
    in `helper_functions.py`

    params:
    X = numpy.ndarray[numpy.ndarray[float]] - m x n
    k = int
    convergence_function = func
    initial_values = None or (MU, SIGMA, PI)

    returns:
    (new_MU, new_SIGMA, new_PI, responsibility)
    new_MU = numpy.ndarray[numpy.ndarray[float]] - k x n
    new_SIGMA = numpy.ndarray[numpy.ndarray[numpy.ndarray[float]]] - k x n x n
    new_PI = numpy.ndarray[float] - k x 1
    responsibility = numpy.ndarray[numpy.ndarray[float]] - k x m
    """
    if initial_values is None:
        initial_values = initialize_parameters(X, k)

    prev_likelihood = likelihood(X, initial_values[2], initial_values[0], initial_values[1], k)
    conv_ctr = 1
    # print("Initial Values: ", initial_values)
    while True:
        r = E_step(X, initial_values[0], initial_values[1], initial_values[2], k)
        new_values = M_step(X, r, k)
        # (new_MU, new_SIGMA, new_PI)
        new_likelihood = likelihood(X, new_values[2], new_values[0], new_values[1], k)
        conv_ctr, converged  = convergence_function(prev_likelihood, new_likelihood, conv_ctr)
        if converged:
            return new_values[0], new_values[1], new_values[2], r

        prev_likelihood = new_likelihood
        initial_values = new_values


def cluster(r):
    """
    Based on a given responsibilities matrix
    return an array of cluster indices.
    Assign each datapoint to a cluster based,
    on component with a max-likelihood
    (maximum responsibility value).

    params:
    r = numpy.ndarray[numpy.ndarray[float]] - k x m - responsibility matrix

    return:
    clusters = numpy.ndarray[int] - m x 1
    """

    clusters = np.argmax(r, axis=0)
    return clusters

def segment(X, MU, k, r):
    """
    Segment the X matrix into k components.
    Returns a matrix where each data point is
    replaced with its max-likelihood component mean.
    E.g., return the original matrix where each pixel's
    intensity replaced with its max-likelihood
    component mean. (the shape is still mxn, not
    original image size)

    params:
    X = numpy.ndarray[numpy.ndarray[float]] - m x n
    MU = numpy.ndarray[numpy.ndarray[float]] - k x n
    k = int
    r = numpy.ndarray[numpy.ndarray[float]] - k x m - responsibility matrix

    returns:
    new_X = numpy.ndarray[numpy.ndarray[float]] - m x n
    """
    clusters = cluster(r)
    clusterised_data = np.copy(X)
    for i in range(k):
        items_to_replace  = np.where(clusters == i)
        clusterised_data[items_to_replace] = MU[i]

    # print(X)
    return clusterised_data


def best_segment(X,k,iters):
    """Determine the best segmentation
    of the image by repeatedly
    training the model and
    calculating its likelihood.
    Return the segment with the
    highest likelihood.

    params:
    X = numpy.ndarray[numpy.ndarray[float]] - m x n
    k = int
    iters = int

    returns:
    (likelihood, segment)
    likelihood = float
    segment = numpy.ndarray[numpy.ndarray[float]]
    """
    best_likelihood = float('-inf')


    for i in range(iters):
        data_set = np.copy(X)
        print("Iteration: ", i)
        MU, SIGMA, PI, r = train_model(data_set, k, default_convergence)
        temp_likelihood = likelihood(data_set, PI, MU, SIGMA, k)
        print("L: ", temp_likelihood)
        if temp_likelihood > best_likelihood:
            b_segment = segment(data_set, MU, k, r)
            best_likelihood = temp_likelihood

    return best_likelihood, b_segment


# export
def improved_initialization(X, k):
    """
    Initialize the training
    process by setting each
    component mean using some algorithm that
    you think might give better means to start with,
    based on the mean calculate covariance matrices,
    and set each component mixing coefficient (PIs)
    to a uniform values
    (e.g. 4 components -> [0.25,0.25,0.25,0.25]).

    params:
    X = numpy.ndarray[numpy.ndarray[float]] - m x n
    k = int

    returns:
    (MU, SIGMA, PI)
    MU = numpy.ndarray[numpy.ndarray[float]] - k x n
    SIGMA = numpy.ndarray[numpy.ndarray[numpy.ndarray[float]]] - k x n x n
    PI = numpy.ndarray[float] - k x 1
    """
    best_likelihood = float('-inf')

    for i in range(5):
        data_set = np.copy(X)
        print("Iteration: ", i)
        MU, SIGMA, PI, r = train_model(data_set, k, default_convergence)
        temp_likelihood = likelihood(data_set, PI, MU, SIGMA, k)
        print("L: ", temp_likelihood)
        if temp_likelihood > best_likelihood:
            best_likelihood = temp_likelihood
            best_mu, best_sigma, best_pi  = MU, SIGMA, PI

    covariances = []
    for each_mean in best_mu:
        Y = X - each_mean
        h, w = X.shape
        sigma = Y.T @ Y / h
        covariances.append(sigma)

    coefficients = np.full((k, 1), 1/k)

    return best_mu, np.array(covariances), coefficients


def new_convergence_function(previous_variables, new_variables, conv_ctr,
                             conv_ctr_cap=10):
    """
    Convergence function
    based on parameters:
    when all variables vary by
    less than 10% from the previous
    iteration's variables, increase
    the convergence counter.

    params:
    previous_variables = [numpy.ndarray[float]]
                         containing [means, variances, mixing_coefficients]
    new_variables = [numpy.ndarray[float]]
                    containing [means, variances, mixing_coefficients]
    conv_ctr = int
    conv_ctr_cap = int

    return:
    (conv_crt, converged)
    conv_ctr = int
    converged = boolean
    """

    # Check if the means are same
    m_flag = (-0.1 < (np.array(previous_variables[0]) - np.array(new_variables[0])).all() < 0.1)
    v_flag = (-0.1 < (np.array(previous_variables[1]) - np.array(new_variables[1])).all() < 0.1)
    c_flag = (-0.1 < (np.array(previous_variables[2]) - np.array(new_variables[2])).all() < 0.1)


    if m_flag and v_flag and c_flag:
        increase_convergence_ctr = True
        # print(previous_variables, new_variables)
    else:
        increase_convergence_ctr = False

    if increase_convergence_ctr:
        conv_ctr += 1
    else:
        conv_ctr = 0

    return conv_ctr, conv_ctr > conv_ctr_cap


def train_model_improved(X, k, convergence_function, initial_values = None):
    """
    Train the mixture model using the
    expectation-maximization algorithm.
    E.g., iterate E and M steps from
    above until convergence.
    If the initial_values are None, initialize them.
    Else it's a tuple of the format (MU, SIGMA, PI).
    Convergence is reached when convergence_function
    returns terminate as True. Use new_convergence_fuction
    implemented above.

    params:
    X = numpy.ndarray[numpy.ndarray[float]] - m x n
    k = int
    convergence_function = func
    initial_values = None or (MU, SIGMA, PI)

    returns:
    (new_MU, new_SIGMA, new_PI, responsibility)
    new_MU = numpy.ndarray[numpy.ndarray[float]] - k x n
    new_SIGMA = numpy.ndarray[numpy.ndarray[numpy.ndarray[float]]] - k x n x n
    new_PI = numpy.ndarray[float] - k x 1
    responsibility = numpy.ndarray[numpy.ndarray[float]] - k x m
    """
    if initial_values is None:
        initial_values = initialize_parameters(X, k)

    conv_ctr = 1
    # print("Initial Values: ", initial_values)
    while True:
        r = E_step(X, initial_values[0], initial_values[1], initial_values[2], k)
        new_values = M_step(X, r, k)
        # (new_MU, new_SIGMA, new_PI)
        conv_ctr, converged  = convergence_function(initial_values, new_values, conv_ctr)
        if converged:
            return new_values[0], new_values[1], new_values[2], r

        initial_values = new_values


def bayes_info_criterion(X, PI, MU, SIGMA, k):
    """
    See description above
    params:
    X = numpy.ndarray[numpy.ndarray[float]] - m x n
    MU = numpy.ndarray[numpy.ndarray[float]] - k x n
    SIGMA = numpy.ndarray[numpy.ndarray[numpy.ndarray[float]]] - k x n x n
    PI = numpy.ndarray[float] - k x 1
    k = int

    return:
    bayes_info_criterion = int
    """
    # this is equal to the number of components times the number of variables per component (mean, variance and mixing coefficient).
    p = k * (k+k)-1
    v =  (p * np.log(X.shape[0])) - (2 * likelihood(X, PI, MU, SIGMA, k))
    # print(int(v))
    return int(v)


def BIC_likelihood_model_test(image_matrix, comp_means):
    """Returns the number of components
    corresponding to the minimum BIC
    and maximum likelihood with respect
    to image_matrix and comp_means.

    params:
    image_matrix = numpy.ndarray[numpy.ndarray[float]] - m x n
    comp_means = list(numpy.ndarray[numpy.ndarray[float]]) - list(k x n) (means for each value of k)

    returns:
    (n_comp_min_bic, n_comp_max_likelihood)
    n_comp_min_bic = int
    n_comp_max_likelihood = int
    """

    bic_values = {}
    l_values = {}
    for each_means in comp_means:
        print("loop")
        covariances = []
        for each_mean in each_means:
            Y = image_matrix - each_mean
            h, w = image_matrix.shape
            sigma = Y.T @ Y / h
            covariances.append(sigma)
        k = each_means.shape[0]
        coefficients = np.full((k, 1), 1 / k)
        improved_params = each_means, np.array(covariances), np.array(coefficients)
        imp_MU, imp_SIGMA, imp_PI, imp_r = train_model(image_matrix, k, default_convergence, initial_values=improved_params)
        new_likelihood = likelihood(image_matrix, imp_PI, imp_MU , imp_SIGMA, k)
        bic_values[k] = bayes_info_criterion(image_matrix, imp_PI, imp_MU, imp_SIGMA, k)
        l_values[k] = new_likelihood

    n_comp_min_bic = min(bic_values, key=bic_values.get)
    n_comp_max_likelihood = max(l_values, key=l_values.get)

    return n_comp_min_bic, n_comp_max_likelihood

