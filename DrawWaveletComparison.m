
function DrawWaveletComparison(images, labels, subbandData)

    % Find one image from each class
    idxNormal = find(labels == 0, 1);
    idxGlaucoma = find(labels == 1, 1);

    if isempty(idxNormal) || isempty(idxGlaucoma)
        error('Both Normal and Glaucoma samples are required.');
    end

    selectedIdx = [idxNormal, idxGlaucoma];

    classNames = {'Normal', 'Glaucoma'};

    subbandNames = {
        'Original', ...
        'LL2', ...
        'LH2', ...
        'HL2', ...
        'HH2', ...
        'LH1', ...
        'HL1', ...
        'HH1'
    };

    figure('Name', '2-Level Haar DWT Comparison', ...
           'Position', [50 100 1800 600]);

    for i = 1:2

        idx = selectedIdx(i);

        % Original image
        originalImg = images{idx};

        % Seven subbands
        subbands = subbandData{idx};

        % Display original image
        subplot(2, 8, (i-1)*8 + 1);

        imshow(originalImg, []);
        title([classNames{i}, ' - Original']);

        % Display seven subbands
        for j = 1:7

            subplot(2, 8, (i-1)*8 + j + 1);

            imagesc(subbands{j});

            axis image off;
            colormap(gca, gray);

            title(subbandNames{j+1}, 'FontSize', 9);

        end
    end

    sgtitle('Two-Level Haar Discrete Wavelet Transform');

end
