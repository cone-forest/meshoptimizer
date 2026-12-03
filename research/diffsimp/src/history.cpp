// SPDX-License-Identifier: MIT

#include "diffsimp.h"

#include <vector>

struct diffsimp_Pass
{
	std::vector<diffsimp_Collapse> collapses;
};

struct diffsimp_History
{
	std::vector<diffsimp_Pass> passes;
};

diffsimp_History* diffsimp_historyCreate(void)
{
	return new diffsimp_History();
}

void diffsimp_historyDestroy(diffsimp_History* history)
{
	delete history;
}

void diffsimp_historyClear(diffsimp_History* history)
{
	if (history == nullptr)
	{
		return;
	}
	history->passes.clear();
}

size_t diffsimp_historyPassCount(const diffsimp_History* history)
{
	if (history == nullptr)
	{
		return 0;
	}
	return history->passes.size();
}

size_t diffsimp_historyCollapseCount(const diffsimp_History* history)
{
	if (history == nullptr)
	{
		return 0;
	}
	size_t count = 0;
	for (const diffsimp_Pass& pass : history->passes)
	{
		count += pass.collapses.size();
	}
	return count;
}

int diffsimp_historySave(const diffsimp_History* history, const char* path)
{
	(void)history;
	(void)path;
	return -1;
}

diffsimp_History* diffsimp_historyLoad(const char* path)
{
	(void)path;
	return nullptr;
}