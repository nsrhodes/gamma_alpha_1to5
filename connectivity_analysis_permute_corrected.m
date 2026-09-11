%%  SCRIPT TO EXAMINE CONNECTIVITY ON OPM DATA

close all
clear
clc

% Run the study configuration
p = gamma_study_config_20250415();
% Overwrite?
clobber = 0;
visual_r = 0;
%parpool('local', 16); % Adjust the number of workers if needed

%% LOAD IN THE CONNECTIVITY MATRICES
tic
edge_table = table();
if visual_r
    temp = p.subject_data.VR_RS;
    inds = find(isnan(temp) | (temp==0));
    p.subject_data(inds,:) = [];
    age = p.subject_data.VR_RS;
else
    age = p.subject_data.age;
end
subjectID_categorical = categorical(p.subject_data.subject);
subjectID = double(subjectID_categorical);

n_regions = 38;
% Iterate over the subjects
for ss = 1:size(p.subject_data, 1)

    disp(num2str(ss))
    temp = load(p.conenctivity.aec_mat_ve_coordinates(p.subject(ss), p.session(ss), p.run(ss), p.task(ss), 'all','3'));
    connMatrices(:,:,ss) = abs(temp.adjmat)./rms(temp.adjmat(find(triu(temp.adjmat,1))),'all');
   
    conn_mat = squeeze(connMatrices(:,:,ss));
    [row,col] = find(triu(ones(n_regions)));
    conn_values = conn_mat(sub2ind(size(conn_mat),row,col));
    
    temp_table = table();
    temp_table.SessionID = repmat(ss, numel(conn_values), 1);
    temp_table.SubjectID = repmat(subjectID(ss), numel(conn_values), 1);
    temp_table.Age = repmat(age(ss), numel(conn_values), 1);
    temp_table.Rows = row;
    temp_table.Col = col;
    temp_table.Connectivity = conn_values;
    edge_table = [edge_table; temp_table]; % Append to the full table
end

nVoxels = size(temp.adjmat,1) * size(temp.adjmat,2);
nSessions = size(p.subject_data,1);

responseVar = reshape(connMatrices, [nVoxels,nSessions])';
avg_conn_mat = mean(connMatrices,3);
avg_conn_mat = avg_conn_mat - diag(diag(avg_conn_mat));

thresh = 0.8*max(avg_conn_mat(:));
avg_conn_mat_thresh = avg_conn_mat.*(avg_conn_mat>thresh);
%% Fit LME model

% Get unique edges
unique_edges = unique(edge_table(:, {'Rows', 'Col'}), 'rows');

% Initialize t-statistics matrix
t_stats_temp = cell(height(unique_edges),1);


% Parallelize LME fitting across edges
parfor i = 1:height(unique_edges)
    rown = unique_edges.Rows(i);
    col = unique_edges.Col(i);
    
    % Subset data for this edge
    edge_data = edge_table(edge_table.Rows == rown & edge_table.Col == col, :);
    
    % Fit LME: Connectivity ~ Age + (1|SubjectID)
    lme = fitlme(edge_data, 'Connectivity ~ Age + (1|SubjectID)');
    
    % Extract t-statistic for Agel
    t_stats_temp{i} = [rown, col, lme.Coefficients.tStat(2)];
end

% Initialize t_stats as a full matrix
t_stats = nan(n_regions, n_regions);

% Populate t_stats from the temporary results
for i = 1:height(unique_edges)
    result = t_stats_temp{i};
    rown = result(1);
    col = result(2);
    t_stat = result(3);
    
    % Fill the t_stats matrix (symmetric)
    t_stats(rown, col) = t_stat;
    t_stats(col, rown) = t_stat; % Symmetry
end

t_stats(eye(size(t_stats))==1)=nan;
threshold = 2.5;

observed_network_pos = t_stats > threshold;
G_observed_pos = graph(observed_network_pos);
bins_observed_pos = conncomp(G_observed_pos);
% Find largest component by number of edges
unique_components = unique(bins_observed_pos);
edge_counts = zeros(size(unique_components));
for i = 1:length(unique_components)
    subgraph_nodes = find(bins_observed_pos == unique_components(i));
    subG = subgraph(G_observed_pos, subgraph_nodes);
    edge_counts(i) = numedges(subG);
end
[~, largest_component_idx] = max(edge_counts);
largest_component_label = unique_components(largest_component_idx);

% Extract largest component subgraph
largest_component_nodes = find(bins_observed_pos == largest_component_label);
largest_subgraph = subgraph(G_observed_pos, largest_component_nodes);

% Compute extent (number of edges in the largest component)
network_stat_pos_observed = numedges(largest_subgraph);

tmp=[];
for i = 1:numedges(largest_subgraph)
    tmp(i) = t_stats(largest_component_nodes(largest_subgraph.Edges.EndNodes(i,1)),largest_component_nodes(largest_subgraph.Edges.EndNodes(i,2)));
end 
network_intensity_pos_observed = sum(tmp);

tValues_pos = zeros(size(t_stats));

for k = 1:network_stat_pos_observed
    i = largest_component_nodes(largest_subgraph.Edges.EndNodes(k,1));
    j = largest_component_nodes(largest_subgraph.Edges.EndNodes(k,2));

    tValues_pos(i,j) = t_stats(i,j);
    tValues_pos(j,i) = tValues_pos(i,j);
end

[~,most_connnectedPos] = max(sum(tValues_pos~=0,2));

observed_network_neg = t_stats < -threshold;
G_observed_neg = graph(observed_network_neg);
bins_observed_neg = conncomp(G_observed_neg);
% Find largest component by number of edges
unique_components = unique(bins_observed_neg);
edge_counts = zeros(size(unique_components));
for i = 1:length(unique_components)
    subgraph_nodes = find(bins_observed_neg == unique_components(i));
    subG = subgraph(G_observed_neg, subgraph_nodes);
    edge_counts(i) = numedges(subG);
end
[~, largest_component_idx] = max(edge_counts);
largest_component_label = unique_components(largest_component_idx);

% Extract largest component subgraph
largest_component_nodes = find(bins_observed_neg == largest_component_label);
largest_subgraph = subgraph(G_observed_neg, largest_component_nodes);

% Compute extent (number of edges in the largest component)
network_stat_neg_observed = numedges(largest_subgraph);

tmp=[];
for i = 1:numedges(largest_subgraph)
    tmp(i) = t_stats(largest_component_nodes(largest_subgraph.Edges.EndNodes(i,1)),largest_component_nodes(largest_subgraph.Edges.EndNodes(i,2)));
end 
network_intensity_neg_observed = sum(tmp);

tValues = zeros(size(t_stats));

for k = 1:network_stat_neg_observed
    i = largest_component_nodes(largest_subgraph.Edges.EndNodes(k,1));
    j = largest_component_nodes(largest_subgraph.Edges.EndNodes(k,2));

    tValues(i,j) = t_stats(i,j);
    tValues(j,i) = tValues(i,j);
end

[~,most_connnected] = max(sum(tValues~=0,2));
%save('/d/mjt/9/projects/OPM-Analysis/OPM_gamma/analysis/connectivity/alpha_nets.mat','tValues','tValues_pos','avg_conn_mat_thresh')

%% PERMUTE 


% Set up permutation parameters
n_permutations = 5000;
network_stat_pos = zeros(n_permutations, 1);
network_stat_neg = zeros(n_permutations, 1);
network_intensity_pos = zeros(n_permutations, 1);
network_intensity_neg = zeros(n_permutations, 1);
unique_subjects = unique(subjectID);
single_scan_IDs = unique_subjects(arrayfun(@(s) sum(subjectID == s) == 1, unique_subjects));
single_scan_subjects = find(ismember(subjectID,single_scan_IDs));
multi_scan_IDs = setdiff(unique_subjects, single_scan_IDs);
multi_scan_subjects = find(ismember(subjectID,multi_scan_IDs));
% Parallelize across permutations
parfor perm = 1:n_permutations
    perm_t_stats_temp = cell(height(unique_edges),1);
    
    set_perm_multi = cell(length(multi_scan_IDs),1);
    for s = 1:numel(multi_scan_IDs)
        subject_idx = subjectID == multi_scan_IDs(s);
        set_perm_multi{s} = randperm(length(find(subject_idx)));
    end
    set_perm_single = randperm(length(single_scan_subjects));

    % Shuffle data within each subject
    for i = 1:height(unique_edges)
        rown = unique_edges.Rows(i);
        col = unique_edges.Col(i);
        
        % Subset data for this edge
        edge_data = edge_table(edge_table.Rows == rown & edge_table.Col == col, :);
        
        % Permute single scans
        permuted_connectivity = edge_data.Connectivity; % Initialize
        single_scan_values = edge_data.Connectivity(single_scan_subjects);
        permuted_connectivity(single_scan_subjects) = single_scan_values(set_perm_single);

        for s = 1:numel(multi_scan_IDs)
            subject_idx = edge_data.SubjectID == multi_scan_IDs(s);

            % multiple scans - permute residuals within-subject
            residuals = edge_data.Connectivity(subject_idx) - mean(edge_data.Connectivity(subject_idx));
            permuted_residuals = residuals(set_perm_multi{s}); % Permute residuals
            permuted_connectivity(subject_idx) = mean(edge_data.Connectivity(subject_idx)) + permuted_residuals;

        end
        % Fit LME on permuted data
        edge_data.PermutedConnectivity = permuted_connectivity;
        lme = fitlme(edge_data, 'PermutedConnectivity ~ Age + (1|SubjectID)');
        perm_t_stats_temp{i} = [rown, col, lme.Coefficients.tStat(2)];

    end
    % Initialize t_stats as a full matrix
    perm_t_stats = nan(n_regions, n_regions);

    % Populate t_stats from the temporary results
    for i = 1:height(unique_edges)
        result = perm_t_stats_temp{i};
        rown = result(1);
        col = result(2);
        t_stat = result(3);

        % Fill the t_stats matrix (symmetric)
        perm_t_stats(rown, col) = t_stat;
        perm_t_stats(col, rown) = t_stat; % Symmetry
    end

    % Threshold permuted network - POS
    perm_network = ((perm_t_stats) > threshold);
    
    % % Compute sum of connected components
    G_perm = graph(perm_network); % Graph representation
    bins_perm = conncomp(G_perm); % Connected components
    % Find largest component by number of edges
    unique_components = unique(bins_perm);
    edge_counts = zeros(size(unique_components));
    for i = 1:length(unique_components)
        subgraph_nodes = find(bins_perm == unique_components(i));
        subG = subgraph(G_perm, subgraph_nodes);
        edge_counts(i) = numedges(subG);
    end
    [~, largest_component_idx] = max(edge_counts);
    largest_component_label = unique_components(largest_component_idx);

    % Extract largest component subgraph
    largest_component_nodes = find(bins_perm == largest_component_label);
    largest_subgraph = subgraph(G_perm, largest_component_nodes);

    % Compute extent (number of edges in the largest component)
    network_stat_pos(perm) = numedges(largest_subgraph);

    tmp=[];
    for i = 1:numedges(largest_subgraph)
        tmp(i) = perm_t_stats(largest_component_nodes(largest_subgraph.Edges.EndNodes(i,1)),largest_component_nodes(largest_subgraph.Edges.EndNodes(i,2)));
    end
    network_intensity_pos(perm) = sum(tmp);


    % Threshold permuted network - NEG
    perm_network = ((perm_t_stats) < -threshold);
    
    % % Compute sum of connected components
    G_perm = graph(perm_network); % Graph representation
    bins_perm = conncomp(G_perm); % Connected components
    % Find largest component by number of edges
    unique_components = unique(bins_perm);
    edge_counts = zeros(size(unique_components));
    for i = 1:length(unique_components)
        subgraph_nodes = find(bins_perm == unique_components(i));
        subG = subgraph(G_perm, subgraph_nodes);
        edge_counts(i) = numedges(subG);
    end
    [~, largest_component_idx] = max(edge_counts);
    largest_component_label = unique_components(largest_component_idx);

    % Extract largest component subgraph
    largest_component_nodes = find(bins_perm == largest_component_label);
    largest_subgraph = subgraph(G_perm, largest_component_nodes);

    % Compute extent (number of edges in the largest component)
    network_stat_neg(perm) = numedges(largest_subgraph);

    tmp=[];
    for i = 1:numedges(largest_subgraph)
        tmp(i) = perm_t_stats(largest_component_nodes(largest_subgraph.Edges.EndNodes(i,1)),largest_component_nodes(largest_subgraph.Edges.EndNodes(i,2)));
    end
    network_intensity_neg(perm) = sum(tmp);

end
%% Compute significance
% Observed network stat

% Compute p-value
p_value_pos = mean(network_stat_pos >= network_stat_pos_observed);
disp(['P-value for positive network extent: ', num2str(p_value_pos)]);
p_value_pos_int = mean(network_intensity_pos >= network_intensity_pos_observed);
disp(['P-value for positive network intensity: ', num2str(p_value_pos_int)]);

p_value_neg = mean(network_stat_neg >= network_stat_neg_observed);
disp(['P-value for negative network extent: ', num2str(p_value_neg)]);
p_value_neg_int = mean(network_intensity_neg <= network_intensity_neg_observed);
disp(['P-value for negative network intensity: ', num2str(p_value_neg_int)]);
toc

%% Plot network with age

for ss = 1:size(p.subject_data, 1)
    connval_neg(ss) = sum(connMatrices(:,:,ss).*observed_network_neg,'all');
    connval_pos(ss) = sum(connMatrices(:,:,ss).*observed_network_pos,'all');
end

figure;
plot(age,connval_neg,'ko');
xlabel('Age (years)');ylabel('Network Connectivity')
figure;
plot(age,connval_pos,'ko');
xlabel('Age (years)');ylabel('Network Connectivity')

%% Do LME of negative network

% Subset data for this edge
edge_data = table();
edge_data.SessionID = (1:nSessions)';
edge_data.SubjectID = subjectID;
edge_data.Age = age;
edge_data.Connectivity = connval_neg';
% Fit LME: Connectivity ~ Age + (1|SubjectID)
lme = fitlme(edge_data, 'Connectivity ~ Age + (1|SubjectID)');
