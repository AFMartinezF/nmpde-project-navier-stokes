// =====================================================
// 3D rectangular domain with cylindrical through-hole
// Dimensions: 2.2 x 0.41 x 0.41
// Cylinder center: (0.5, 0.2)
// Cylinder radius: 0.05 (diameter D = 0.1)
// =====================================================

// Mesh sizes (default values, overridable from command line)
If (!Exists(lc_coarse))
    lc_coarse = 0.02;
EndIf

If (!Exists(lc_fine))
    lc_fine = 0.002;
EndIf

H = 0.41;
Nz = Ceil(H / lc_coarse);

// -----------------------------------------------------
// 1. Outer domain
// -----------------------------------------------------

Point(1)  = {0.0, 0.0,  0.0, lc_coarse};
Point(10) = {0.0, 0.20, 0.0, lc_coarse};
Point(4)  = {0.0, 0.41, 0.0, lc_coarse};

Point(2)  = {2.2, 0.0,  0.0, lc_coarse};
Point(11) = {2.2, 0.20, 0.0, lc_coarse};
Point(3)  = {2.2, 0.41, 0.0, lc_coarse};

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

Point(5) = {0.50, 0.20, 0.0, lc_fine};
Point(6) = {0.50, 0.15, 0.0, lc_fine};
Point(7) = {0.55, 0.20, 0.0, lc_fine};
Point(8) = {0.50, 0.25, 0.0, lc_fine};
Point(9) = {0.45, 0.20, 0.0, lc_fine};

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
// 6. Physical groups (matching NavierStokes boundary IDs)
// -----------------------------------------------------
// out[0]       = back face (z = H)
// out[1]       = extruded fluid volume
// out[2]       = bottom wall (y = 0, from Line 1)
// out[3], [4]  = outlet      (x = 2.2, from Lines 2, 5)
// out[5]       = top wall    (y = H, from Line 3)
// out[6], [7]  = inlet       (x = 0, from Lines 4, 6)
// out[8..11]   = cylinder    (from Circles 14..17)

Physical Surface("inlet",    1) = {out[6], out[7]};
Physical Surface("outlet",   2) = {out[3], out[4]};
Physical Surface("bottom",   3) = {out[2]};
Physical Surface("top",      4) = {out[5]};
Physical Surface("cylinder", 5) = {out[8], out[9], out[10], out[11]};
Physical Surface("front",    6) = {20};
Physical Surface("back",     7) = {out[0]};

Physical Volume("fluid", 1) = {out[1]};

// -----------------------------------------------------
// 7. Mesh settings
// -----------------------------------------------------

Mesh.CharacteristicLengthMin = lc_fine;
Mesh.CharacteristicLengthMax = lc_coarse;

Mesh.Algorithm3D = 1;

Mesh.MeshSizeExtendFromBoundary = 1;
Mesh.MeshSizeFromPoints = 1;
Mesh.MeshSizeFromCurvature = 1;

// Generate 3D mesh
Mesh 3;