// =====================================================
// 2D rectangular domain with cylindrical through-hole
// Dimensions: 2.2 x 0.41
// Cylinder center: (0.20, 0.20)
// Cylinder radius: 0.05 (diameter D = 0.1)
// =====================================================

// Mesh sizes (default values, overridable from command line)
If (!Exists(lc_coarse))
    lc_coarse = 0.02;
EndIf

If (!Exists(lc_fine))
    lc_fine = 0.002;
EndIf

Point(1)  = {0.0, 0.0,  0.0, lc_coarse};
Point(10) = {0.0, 0.20, 0.0, lc_coarse};
Point(4)  = {0.0, 0.41, 0.0, lc_coarse};

Point(2)  = {2.2, 0.0,  0.0, lc_coarse};
Point(11) = {2.2, 0.20, 0.0, lc_coarse};
Point(3)  = {2.2, 0.41, 0.0, lc_coarse};

Line(1) = {1, 2};
Line(2) = {2, 11};
Line(5) = {11, 3};
Line(3) = {3, 4};
Line(4) = {4, 10};
Line(6) = {10, 1};

// Circle center (0.20, 0.20), radius 0.05
Point(5) = {0.20, 0.20, 0.0, lc_fine};
Point(6) = {0.20, 0.15, 0.0, lc_fine};
Point(7) = {0.25, 0.20, 0.0, lc_fine};
Point(8) = {0.20, 0.25, 0.0, lc_fine};
Point(9) = {0.15, 0.20, 0.0, lc_fine};

Circle(14) = {6, 5, 7};
Circle(15) = {7, 5, 8};
Circle(16) = {8, 5, 9};
Circle(17) = {9, 5, 6};

// Middle line segments at y = 0.20 (left and right of the circle)
Line(12) = {10, 9};
Line(13) = {7, 11};

// Outer loop and circular hole loop
Curve Loop(18) = {1, 2, 5, 3, 4, 6};
Curve Loop(19) = {14, 15, 16, 17};
Plane Surface(20) = {18, 19};

// Embed the middle line segments so mesh edges align along y = 0.20
Curve{12, 13} In Surface{20};

// -----------------------------------------------------
// Physical groups (matching NavierStokes boundary IDs)
// -----------------------------------------------------
Physical Curve("inlet",    1) = {4, 6};
Physical Curve("outlet",   2) = {2, 5};
Physical Curve("bottom",   3) = {1};
Physical Curve("top",      4) = {3};
Physical Curve("cylinder", 5) = {14, 15, 16, 17};

Physical Surface("fluid",  1) = {20};

// -----------------------------------------------------
// Mesh settings
// -----------------------------------------------------
Mesh.CharacteristicLengthMin = lc_fine;
Mesh.CharacteristicLengthMax = lc_coarse;
Mesh.MeshSizeExtendFromBoundary = 1;
Mesh.MeshSizeFromPoints = 1;
Mesh.MeshSizeFromCurvature = 1;

// Generate 2D mesh
Mesh 2;