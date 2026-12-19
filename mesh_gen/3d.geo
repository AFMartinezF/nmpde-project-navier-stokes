
// =====================================================
// 3D rectangular domain with cylindrical through-hole
// Dimensions: 220 x 41 x 41
// Cylinder center: (50, 50)
// Cylinder radius: 5
// =====================================================

// Mesh sizes (default values, overridable from command line)
If (!Exists(lc_coarse))
    lc_coarse = 2.0;
EndIf

If (!Exists(lc_fine))
    lc_fine = 0.2;
EndIf

H = 41;
Nz = Ceil(H / lc_coarse);



// -----------------------------------------------------
// 1. Outer domain
// -----------------------------------------------------

Point(1)  = {0, 0, 0, lc_coarse};
Point(10) = {0, 20, 0, lc_coarse};
Point(4)  = {0, 41, 0, lc_coarse};

Point(2)  = {220, 0, 0, lc_coarse};
Point(11) = {220, 20, 0, lc_coarse};
Point(3)  = {220, 41, 0, lc_coarse};

// Outer boundary
Line(1) = {1, 2};
Line(2) = {2, 11};
Line(5) = {11, 3};
Line(3) = {3, 4};
Line(4) = {4, 10};
Line(6) = {10, 1};

// -----------------------------------------------------
// 2. Circular hole
// -----------------------------------------------------

Point(5) = {50, 20, 0, lc_fine};
Point(6) = {50, 15, 0, lc_fine};
Point(7) = {55, 20, 0, lc_fine};
Point(8) = {50, 25, 0, lc_fine};
Point(9) = {45, 20, 0, lc_fine};

Circle(14) = {6, 5, 7};
Circle(15) = {7, 5, 8};
Circle(16) = {8, 5, 9};
Circle(17) = {9, 5, 6};

// -----------------------------------------------------
// 3. Middle line segments
// -----------------------------------------------------

Line(12) = {10, 9};
Line(13) = {7, 11};

// -----------------------------------------------------
// 4. Create 2D surface with circular hole
// -----------------------------------------------------

Curve Loop(18) = {1, 2, 5, 3, 4, 6};
Curve Loop(19) = {14, 15, 16, 17};

Plane Surface(20) = {18, 19};

// Embed middle line segments
Curve{12, 13} In Surface{20};

// -----------------------------------------------------
// 5. Extrude surface into 3D
// -----------------------------------------------------

out[] = Extrude {0, 0, H} {
    Surface{20};
    Layers{Nz};
};

// -----------------------------------------------------
// 6. Mesh settings
// -----------------------------------------------------

Mesh.CharacteristicLengthMin = lc_fine;
Mesh.CharacteristicLengthMax = lc_coarse;

Mesh.Algorithm3D = 1;

Mesh.MeshSizeExtendFromBoundary = 1;
Mesh.MeshSizeFromPoints = 1;
Mesh.MeshSizeFromCurvature = 1;

// Generate 3D mesh
Mesh 3;
