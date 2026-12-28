classdef PointMass
    %POINTMASS Inverse dynamics of a unit point mass per joint.
    %
    % A PointMass gives each joint the torque tau = d2q/dt2, its
    % acceleration. Torque limits and automatic computation of torque
    % coefficients need inverse dynamics. Pass a PointMass as InverseDynamics
    % to copp.Robot when the torque of each joint is its acceleration,
    % for example to bound accelerations with a torque limit or penalize
    % them with a torque objective. COPP computes these torques without
    % calling MATLAB code.
    %
    % Example:
    %   robot = copp.Robot(2, InverseDynamics=copp.PointMass(2));

    properties (SetAccess = immutable)
        %DIM Number of joints.
        dim (1,1) double = 1
    end

    methods
        function obj = PointMass(dim)
            %POINTMASS Point masses for DIM joints.
            %
            % OBJ = copp.PointMass(DIM) gives the inverse dynamics of a
            % robot with DIM joints. copp.Robot raises
            % copp:InvalidArgument when DIM differs from its number of
            % joints.
            arguments
                dim (1,1) {mustBeNumeric, mustBeReal, mustBeInteger, mustBePositive}
            end
            obj.dim = double(dim);
        end
    end
end
