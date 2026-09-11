%%  SCRIPT TO EXAMINE CONNECTIVITY ON OPM DATA

close all
clear
clc
addpath(genpath('/d/mjt/s4/toolboxes/NBS1.2/'));

% Run the study configuration
p = gamma_study_config_20250415_alpha();
% Overwrite?
clobber = 0;

%parpool('local', 16); % Adjust the number of workers if needed

%% LOAD IN THE CONNECTIVITY MATRICES

subjectID_categorical = categorical(p.subject_data.subject);
subjectID = double(subjectID_categorical);

n_regions = 38;
% Iterate over the subjects
for ss = 1:size(p.subject_data, 1)

    disp(num2str(ss))
    temp = load(p.conenctivity.aec_mat_ve_coordinates(p.subject(ss), p.session(ss), p.run(ss), p.task(ss), 'all','1'));
    connMatrices(:,:,ss) = abs(temp.adjmat)./rms(temp.adjmat(find(triu(temp.adjmat,1))),'all');
  
end

save('/d/mjt/9/projects/OPM-Analysis/OPM_gamma/analysis/connectivity/cross_sectional_connmats_alpha.mat','connMatrices');

%% MAKE DESIGN MATRIX
num_subs = size(p.subject_data, 1);
design = [ones(num_subs,1),p.subject_data.age];

writematrix(design,'/d/mjt/9/projects/OPM-Analysis/OPM_gamma/analysis/connectivity/design_mat.txt','Delimiter','tab')


coord_path = '/d/mjt/9/projects/OPM/opm_pipeline_templates/Adult/meg38_COG.txt';

node_path = '/d/mjt/9/projects/OPM/opm_pipeline_templates/Adult/meg38_labels.txt';

%% PLOT IN BRAINNET
addpath /d/mjt/s4/toolboxes/brainnetviewer/2019-10-31/
addpath /d/mjt/s4/toolboxes/brain-connectivity-toolbox/2019_03_03_BCT/

% To plot separate networks = true, to merge networks = false
plotSeparateNetworks = true;

% Define input files for node and edge file creation
node_coords = load('/d/mjt/9/projects/OPM/opm_pipeline_templates/Adult/meg38_COG.txt');
node_labels = readtable('/d/mjt/9/projects/OPM/opm_pipeline_templates/Adult/meg38_labels.txt', 'Delimiter', '\t', 'ReadVariableNames', false);
node_labels = node_labels.Var1;
node_cat = load('./data/connectivity_plot_files/meg38_node_categories.txt');


% File suffixes required by the brainnetviewer toolbox
postfixes = {'nbsdata', 'nbsdesign', 'nbsoutput'};

% Ask user to indicate NBS output file
[nbspath,nbsdir] = uigetfile(['*_', postfixes{3}, '.mat'], 'NBS Output');
nbsoutputpath = fullfile(nbsdir,nbspath);

% Ask user to indicate connectivity matrix
[nbspath,nbsdir] = uigetfile(fullfile(nbsdir,['*_', postfixes{1}, '.mat']), 'NBS Data');
datapath = fullfile(nbsdir,nbspath);

% Ask user to indicate design matrix
[nbspath,nbsdir] = uigetfile(fullfile(nbsdir,['*_', postfixes{2}, '.mat;*_', postfixes{2}, '.txt']), 'NBS Design');
designpath = fullfile(nbsdir,nbspath);

% construct output paths
[a,b,~] = fileparts(nbsoutputpath);
nodepath = fullfile(a,[b,'.node']);
edgepath = fullfile(a,[b,'.edge']);    

% Load matrices
fprintf('Loading... \n%s\n%s\n%s\n', nbsoutputpath, datapath, designpath);
nbsdata = load(nbsoutputpath);
design = load(designpath);
data = load(datapath);

% If design was a mat file, then extract the first variable
if isstruct(design)
    fn = fieldnames(design);
    design = design.(fn{1});
end
%design = logical(design);

% load in the average
fn = fieldnames(data);
data = data.(fn{1});

% Get nummat = total number of networks that come out of NBS
num_networks = length(nbsdata.nbs.NBS.con_mat);

% Loop through networks and get significant connections

if plotSeparateNetworks
    comb = cell(num_networks,1);
    % comb contains all the NBS output that corresponds to the NBS network
    for kk = 1:num_networks 

        % Get the significant edges, convert them from sparse to full 
        % matrix, and convert to logical
        comb{kk} = logical(full(nbsdata.nbs.NBS.con_mat{kk}));

        % Make comb symmetric (nbs outputs only what's above the diagonal)
        comb{kk} = comb{kk} | comb{kk}';
    end
else
    comb = {false(size(nbsdata.nbs.NBS.con_mat{1}))};
    for kk = 1:num_networks
        comb{1} = comb{1} | logical(full(nbsdata.nbs.NBS.con_mat{kk}));
    end
    
    comb{1} = comb{1} | comb{1}';
end

% Create edge file and node file

for kk = 1:num_networks
    %%% Edge file
    % compute mean difference
    % Assuming there are two groups (active vs baseline or ASD vs TDC)
    size_data = size(data, 3);
    group_1 = 1:size_data/2;
    group_2 = size_data/2+1:size_data;
    meandiffmat = mean(data(:,:,group_2), 3) - mean(data(:,:,group_1), 3);
    meandiffmat(isnan(meandiffmat)) = 0;
  
    % threshold mean diff mat by combined NBS results to get edge file
    edge = meandiffmat .* comb{kk};
    edge(isnan(edge)) = 0;
    save(edgepath, '-ascii', 'edge');
    
    %%% Node file
    % compute node degree (the number of connections per node)
    node_size = degrees_und(comb{kk})';

    % construct node file
    t = table();
    t.Var1 = node_coords(:,1);
    t.Var2 = node_coords(:,2);
    t.Var3 = node_coords(:,3);
    t.Var4 = reshape(node_cat,[],1);
    t.Var5 = node_size;
    t.Var6 = reshape(node_labels,[],1);

    writetable(t, nodepath, 'FileType', 'text', 'Delimiter', '\t', 'WriteVariableNames', false);
end

%% PLOT IN BRAINNET 
addpath('/d/mjt/s4/toolboxes/brainnetviewer/2019-10-31/')

edgepath = '../analysis/connectivity/NBS_output_highgamma_neg_ttest_thresh2_p033.edge';
nodepath = '../analysis/connectivity/NBS_output_highgamma_neg_ttest_thresh2_p033.node';
options = './data/connectivity_plot_files/brainnetoptions.mat';

plotInBrainNet(edgepath, nodepath, 'options', options)