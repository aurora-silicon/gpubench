// SPDX-License-Identifier: GPL-2.0-only
#include "gb_common.h"
#include "gb_games_ref.h"
#include <math.h>

static bool
valid(float drawn, float cleared)
{
   const float pixels[] = {drawn, 1.0f, 1.0f, cleared};
   struct gb_check check = {0};
   gb_cp_depth_check_d32f(&check, pixels, 2, 2, 0.25f, 1.0f);
   return check.done && check.valid;
}

int
main(void)
{
   if (!valid(0.25f, 1.0f) || !valid(0.250001f, 1.0f))
      return 1;
   if (valid(0.5f, 1.0f) || valid(0.25f, 0.0f))
      return 2;
   if (valid(NAN, 1.0f) || valid(0.25f, NAN))
      return 3;
   return 0;
}
