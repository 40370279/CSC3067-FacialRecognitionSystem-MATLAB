
function [xsup,w,b,pos,timeps,alpha]=svmclassL2LS(x,y,c,lambda,kernel,kerneloption,verbose,span,qpsize,chunksize)
% SVM for large-scale classification with stopping condition
% Stops when objective value is below 1e-6 or reaches max_iterations

n = size(y,1);
if nargin < 10
    chunksize = 100;
end
if nargin < 9
    qpsize = 100; 
end
if nargin < 8
    span = [];
end

max_iterations = 10000;  % Set maximum iterations
objective_threshold = 1e-6;  % Set objective value threshold

kkttol = 1e-5£»
difftol = 1e-12;

alpha = zeros(n,1);
alphaold = zeros(n,1);
workingset = zeros(n,1);

class1 = (y >= 0);
class0 = (y < 0)
iteration = 0;

while 1
    % Calculate support vectors (SVs)
    SV = (abs(alpha) > difftol);
    
    % Compute the SVM output
    if iteration == 0
        changedSV = find(SV);
        changedAlpha = alpha(changedSV);
        s = zeros(n,1);
    else
        changedSV = find(abs(alpha - alphaold) > difftol);
        changedAlpha = alpha(changedSV) - alphaold(changedSV);
    end
    
    if ~isempty(changedSV)
        for i = 1:ceil(n/chunksize)
            ind1 = (1 + (i-1)*chunksize) : min(n, i*chunksize);
            for j = 1:ceil(length(changedSV)/chunksize)
                ind2 = (1 + (j-1)*chunksize) : min(length(changedSV), j*chunksize);
                
                kchunk = svmkernel(x(ind1,:), kernel, kerneloption, x(changedSV(ind2),:));
                coeff = changedAlpha(ind2) .* y(changedSV(ind2));
                s(ind1) = s(ind1) + kchunk * coeff;
            end
        end
    end
    
    % Update bias term
    if sum(SV) > 0
        bias = mean(y(SV) - s(SV) - y(SV) .* alpha(SV) / c);
    else
        bias = 0;
    end
    
    % KKT conditions
    kkt = (s + bias) .* y - 1;
    kktviolation = (SV & (abs(abs(kkt) - alpha / c) > kkttol)) | (~SV & (kkt < -kkttol));
    
    % Stop if no KKT violations
    if sum(kktviolation) == 0
        disp('No KKT violations, stopping.');
        break;
    end
    
    % Calculate the objective value
    obj = 0.5 * alpha' * (s .* y) - sum(alpha);
    if verbose > 0
        fprintf('i: %d, Objective Val: %.7f, KKT Violations: %d\n', iteration, obj, sum(kktviolation));
    end
    
    % Stop if objective value is below threshold
    if obj < objective_threshold
        disp('Objective value below threshold, stopping.');
        break;
    end
    
    % Stop if max_iterations reached
    if iteration >= max_iterations
        disp('Max iterations reached, stopping.');
        break;
    end
    
    % Update alpha
    alphaold = alpha;
    aux = zeros(size(alpha));
    aux(changedSV) = changedAlpha;
    alpha = aux;

    iteration = iteration + 1;
end

% Extract support vectors and weights
SV = (abs(alpha) > difftol);
pos = find(SV);
xsup = x(pos,:);
w = alpha(pos) .* y(pos);
b = bias;
timeps = [];
alpha = alpha(pos);

end
