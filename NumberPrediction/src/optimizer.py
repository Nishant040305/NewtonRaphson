import numpy as np

class NewtonRaphsonOptimizer:
    def __init__(self, max_iter=10, tol=1e-6, reg_lambda=0.1):
        """
        Args:
            max_iter: Maximum number of iterations.
            tol: Convergence tolerance.
            reg_lambda: Regularization strength (L2) to ensure Hessian invertibility.
        """
        self.max_iter = max_iter
        self.tol = tol
        self.reg_lambda = reg_lambda
        self.losses = []

    def sigmoid(self, z):
        return 1 / (1 + np.exp(-z))

    def compute_loss(self, X, y, theta):
        """
        Computes the regularized binary cross-entropy loss.
        """
        m = len(y)
        h = self.sigmoid(X @ theta)
        # Add epsilon to avoid log(0)
        epsilon = 1e-15
        loss = (-1/m) * (y @ np.log(h + epsilon) + (1 - y) @ np.log(1 - h + epsilon))
        reg_loss = (self.reg_lambda / (2 * m)) * np.sum(theta[1:]**2) # Don't regularize bias
        return loss + reg_loss

    def compute_gradient_hessian(self, X, y, theta):
        """
        Computes Gradient and Hessian for Logistic Regression.
        """
        m = X.shape[0]
        h = self.sigmoid(X @ theta)
        
        # Gradient: (1/m) * X^T (h - y) + (lambda/m) * theta
        regularization_term = (self.reg_lambda / m) * theta
        regularization_term[0] = 0 # Don't regularize bias
        gradient = (1/m) * (X.T @ (h - y)) + regularization_term
        
        # Hessian: (1/m) * X^T S X + (lambda/m) * I
        # where S is diagonal matrix with s_ii = h_i * (1 - h_i)
        # Hessian: (1/m) * X^T S X + (lambda/m) * I
        # where S is diagonal matrix with s_ii = h_i * (1 - h_i)
        # We avoid creating the full S matrix (m x m) which is huge.
        # Instead, we compute X^T S X as (X.T * (h * (1 - h))) @ X
        
        weight = h * (1 - h) # shape (m,)
        # Broadcast multiplication: Multiply each column of X.T by weight
        # X.T is (n, m), weight is (m,) -> weight broadcasts to each row of X.T? No.
        # We want to scale each column j of X.T by weight[j].
        # In numpy, X.T * weight does row-wise multiplication if weight is (m,).
        # Wait, X.T is (n, m). weight is (m,).
        # X.T * weight will try to align last dim. m matches m. So it multiplies each row of X.T by weight.
        # This effectively scales column j of original X? No. 
        # Row i of X.T is the i-th feature across all samples.
        # We want to scale the contribution of each sample.
        # Sample j contributes x^(j) * x^(j).T * w_j.
        # So we want to weight the columns of X.T.
        
        # (X.T * weight) @ X
        # shape: (n, m) * (m,) -> (n, m) ?
        # element-wise multiplication.
        # Yes, standard broadcasting rules: (n, m) and (m,) -> match last dim. 
        # So it multiplies every row of X.T by weight.
        # Row k of X.T is (x_{1k}, x_{2k}, ... x_{mk}).
        # We multiply by (w_1, w_2, ... w_m).
        # So we get (x_{1k}w_1, x_{2k}w_2, ...).
        # This is exactly what we want: scale each sample's feature by its weight.
        
        Hessian = (1/m) * (X.T * weight) @ X
        
        # Add regularization to diagonal to ensure invertibility
        reg_matrix = (self.reg_lambda / m) * np.eye(theta.shape[0])
        reg_matrix[0, 0] = 0
        Hessian += reg_matrix
        
        return gradient, Hessian

    def fit(self, X, y, initial_theta):
        """
        Optimizes theta using Newton-Raphson method.
        """
        theta = initial_theta.copy()
        
        for i in range(self.max_iter):
            loss = self.compute_loss(X, y, theta)
            self.losses.append(loss)
            
            gradient, hessian = self.compute_gradient_hessian(X, y, theta)
            
            # Newton-Raphson update: theta = theta - H^-1 * g
            try:
                delta = np.linalg.solve(hessian, gradient)
            except np.linalg.LinAlgError:
                print("Hessian is singular! using pseudo-inverse.")
                delta = np.linalg.pinv(hessian) @ gradient
                
            theta -= delta
            
            # Check for convergence
            if np.linalg.norm(delta) < self.tol:
                print(f"Converged at iteration {i}")
                break
            
            print(f"Iteration {i}: Loss {loss:.6f}")
            
        return theta
