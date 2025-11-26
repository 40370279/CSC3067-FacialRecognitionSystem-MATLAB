function [images, labels] = loadFaceImagesFromFolder(folderPath, augmented)
    % load images
    facePath = fullfile(folderPath, 'face');
    nonFacePath = fullfile(folderPath, 'non-face');

    faceFiles = dir(fullfile(facePath, '*.png'));
    nonFaceFiles = dir(fullfile(nonFacePath, '*.png'));

    images = [];
    labels = [];

    % face
    for i = 1:length(faceFiles)
        img = imread(fullfile(facePath, faceFiles(i).name));
        if size(img, 3) > 1
            img = rgb2gray(img);
        end
        img = imresize(img, [27, 18]);
        vector = double(img(:)');
        images = [images; vector];
        labels = [labels; 1];

        if augmented
            img_flipped = fliplr(img);
            images = [images; double(img_flipped(:)')];
            labels = [labels; 1];
        end
    end

    % non-face
    for i = 1:length(nonFaceFiles)
        img = imread(fullfile(nonFacePath, nonFaceFiles(i).name));
        if size(img, 3) > 1
            img = rgb2gray(img);
        end
        img = imresize(img, [27, 18]);
        vector = double(img(:)');
        images = [images; vector];
        labels = [labels; 0];

        if augmented
            img_flipped = fliplr(img);
            images = [images; double(img_flipped(:)')];
            labels = [labels; 0];
        end
    end
end