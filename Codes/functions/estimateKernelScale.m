function kernelScale = estimateKernelScale(features)
    % estimate KernelScale 
    
    distances = pdist2(features, features); 
    
    distances = distances(:); 
    
    distances = distances(distances > 0);
    
    kernelScale = median(distances);
end